<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  ArrowDownToLine, ArrowRight, ArrowUp, ArrowUpRight, Bell, BookOpenText, Check,
  ChevronDown, ChevronLeft, ChevronRight, Clock3, FileCheck2,
  Eye, FilePlus2, FileText, Files, ImagePlus, LayoutList, LockKeyhole,
  LoaderCircle, Menu, MessageSquareText, MoreHorizontal, Plus, Presentation, Search, Maximize2, Minimize2,
  ShieldCheck, SlidersHorizontal, Sparkles, Trash2, Upload, Users, X, LogOut
} from 'lucide-vue-next'
import { answerQuestion, initialDocuments, initialTasks, type LibraryDocument, type View, type WorkTask } from './data'
import { AnswerStreamError, clearToken, collaborateArtifact, composeAndRunFromQuestion, confirmArtifact, confirmArtifactEdit, createArtifact, deleteConversation, downloadArtifact, downloadDocumentOriginal, generateSlideVisuals, getArtifact, getCapabilities, getCollaborationRun, getConversation, getCurrentUser, getDocument, getDocumentPreview, getModelUseStatus, getSlideVisualImage, getWorkflowConversation, listArtifacts, listAuditEvents, listConversations, listDocuments, listPendingDocuments, listPendingVersions, login, logout, previewArtifact, publishDocument, publishDocumentVersion, reflectArtifact, reviewArtifact, saveArtifactNotes, savedToken, sessionExpiredEvent, setModelUseApproval, streamConversationAnswer, uploadDocument, uploadDocumentVersion, type Artifact, type AuditEvent, type Citation, type Clarification, type CollaborationRun, type ComparisonReview, type ConversationSummary, type CurrentUser, type DocumentPreview, type EditProposal, type ModelUseStatus, type PendingDocument, type PendingVersion, type PresentationBrief } from './auth'
import AgentCollaborationTimeline from './AgentCollaborationTimeline.vue'
import DepartmentMeeting from './DepartmentMeeting.vue'
import ListPager from './ListPager.vue'
import LoginScreen from './LoginScreen.vue'
import TasksPage from './TasksPage.vue'
import { renderGeneralAnswer } from './answerMarkdown'
import { documentActions } from './documentActions'

const sessionState = ref<'loading' | 'login' | 'ready' | 'demo'>('loading')
const currentUser = ref<CurrentUser | null>(null)
type ConversationSyncEvent = { scope: string; action: 'upsert' | 'delete'; conversationId: string; sender: string }
const conversationSyncChannelName = 'enterprise-agent-conversations-v1'
const conversationSyncStorageKey = 'enterprise-agent-conversations-event-v1'
const conversationSyncSender = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`
let conversationSyncChannel: BroadcastChannel | null = null
let pendingConversationSync: string | null = null
let conversationSyncSequence = 0
function conversationScope(): string | null {
  return currentUser.value ? `${currentUser.value.org_id}:${currentUser.value.user_id}` : null
}
function publishConversationSync(action: ConversationSyncEvent['action'], conversationId: string) {
  const scope = conversationScope()
  if (!scope) return
  const event: ConversationSyncEvent = { scope, action, conversationId, sender: conversationSyncSender }
  conversationSyncChannel?.postMessage(event)
  try { localStorage.setItem(conversationSyncStorageKey, JSON.stringify(event)) } catch { /* Storage can be unavailable. */ }
}
function validConversationSyncEvent(value: unknown): value is ConversationSyncEvent {
  if (!value || typeof value !== 'object') return false
  const event = value as Partial<ConversationSyncEvent>
  return event.scope === conversationScope() && event.sender !== conversationSyncSender &&
    (event.action === 'upsert' || event.action === 'delete') &&
    typeof event.conversationId === 'string' && event.conversationId.length > 0
}
async function receiveConversationSync(value: unknown) {
  if (sessionState.value !== 'ready' || !validConversationSyncEvent(value)) return
  const event = value
  if (event.action === 'delete' && activeConversationId.value === event.conversationId) {
    const draft = question.value
    answerAbort?.abort()
    answerAbort = null
    questionBusy.value = false
    newChat()
    question.value = draft
    notify('当前会话已在另一标签页删除')
  }
  if (event.action === 'upsert' && activeConversationId.value === event.conversationId) {
    if (questionBusy.value || conversationLoading.value) pendingConversationSync = event.conversationId
    else void syncActiveConversation(event.conversationId)
  }
  await refreshConversations()
}
function onConversationStorage(event: StorageEvent) {
  if (event.key !== conversationSyncStorageKey || !event.newValue) return
  try { void receiveConversationSync(JSON.parse(event.newValue)) } catch { /* Ignore malformed events. */ }
}
async function reconcileConversationsOnFocus() {
  if (sessionState.value !== 'ready') return
  const scope = conversationScope()
  const token = savedToken()
  try {
    const items = await listConversations()
    if (scope !== conversationScope() || token !== savedToken() || sessionState.value !== 'ready') return
    conversationListSequence++
    conversations.value = items
    const active = activeConversationId.value
    if (active && !items.some(item => item.id === active)) {
      const draft = question.value
      answerAbort?.abort()
      answerAbort = null
      questionBusy.value = false
      newChat()
      question.value = draft
      notify('当前会话已删除')
    } else if (active && !questionBusy.value && !conversationLoading.value) {
      void syncActiveConversation(active)
    }
  } catch { /* The existing list stays available while offline. */ }
}
function onConversationFocus() { void reconcileConversationsOnFocus(); void refreshSelectedModelUseStatuses(); void refreshSelectedDocModelUseStatus() }
function onConversationVisibility() { if (!document.hidden) onConversationFocus() }
function onSessionExpired() {
  if (sessionState.value !== 'ready' && sessionState.value !== 'loading') return
  resetSession()
  loginError.value = '登录已失效，请重新登录'
}
onMounted(() => {
  if (typeof BroadcastChannel !== 'undefined') {
    conversationSyncChannel = new BroadcastChannel(conversationSyncChannelName)
    conversationSyncChannel.onmessage = event => { void receiveConversationSync(event.data) }
  }
  window.addEventListener('storage', onConversationStorage)
  window.addEventListener('focus', onConversationFocus)
  window.addEventListener(sessionExpiredEvent, onSessionExpired)
  document.addEventListener('visibilitychange', onConversationVisibility)
})
onUnmounted(() => {
  conversationSyncChannel?.close()
  window.removeEventListener('storage', onConversationStorage)
  window.removeEventListener('focus', onConversationFocus)
  window.removeEventListener(sessionExpiredEvent, onSessionExpired)
  document.removeEventListener('visibilitychange', onConversationVisibility)
})
const username = ref('')
const password = ref('')
const showPassword = ref(false)
const loginError = ref('')
const loginBusy = ref(false)
const roleNames: Record<CurrentUser['role'], string> = {
  employee: '普通员工', department_manager: '部门负责人',
  knowledge_admin: '知识管理员', system_admin: '系统管理员'
}

onMounted(async () => {
  if (!savedToken()) { sessionState.value = 'login'; return }
  try {
    currentUser.value = await getCurrentUser()
    sessionState.value = 'ready'
    messages.value = []
    void refreshDocuments()
    void refreshWorkspace()
    void refreshCapabilities()
    void refreshAuditEvents()
    void restoreActiveConversation()
  } catch {
    clearToken()
    sessionState.value = 'login'
  }
})

async function submitLogin() {
  if (loginBusy.value) return
  loginError.value = ''
  loginBusy.value = true
  try {
    currentUser.value = await login(username.value.trim(), password.value)
    password.value = ''
    showPassword.value = false
    sessionState.value = 'ready'
    focusEntry.value = true
    navigate('assistant')
    messages.value = []
    void refreshDocuments()
    void refreshWorkspace()
    void refreshCapabilities()
    void refreshAuditEvents()
    void restoreActiveConversation()
  } catch (error) {
    loginError.value = error instanceof Error ? error.message : '登录失败'
  } finally {
    loginBusy.value = false
  }
}

function resetSession() {
  conversationSyncSequence++
  pendingConversationSync = null
  questionBusy.value = false
  conversationLoadSequence++
  conversationLoading.value = false
  answerAbort?.abort()
  answerAbort = null
  clearPendingAnswer()
  clearToken()
  currentUser.value = null
  password.value = ''
  showPassword.value = false
  sessionState.value = 'login'
  focusEntry.value = true
  question.value = ''
  toast.value = ''
  docs.value = []
  docSources.value = []
  preparedQuestion.value = null
  reviewEdits.value = []
  docNoteEdits.value = []
  slideNoteEdits.value = []
  outline.value = []
  draftReady.value = false
  slideReady.value = false
  draftTitle.value = '差旅报销流程说明'
  draftGoal.value = '梳理申请、审批、财务审核及到账时间，面向新员工阅读。'
  comparisonTopics.value = '适用范围\n审批流程\n时间与条件'
  slideOutline.value = []
  selectedFile.value = null
  versionFile.value = null
  uploadOpen.value = false
  uploadName.value = ''
  editingArtifactId.value = null
  editingSourceId.value = null
  selectedSourceIds.value = []
  closeEditPreview()
  selectedDoc.value = null
  messages.value = []
  conversations.value = []
  activeConversationId.value = null
  conversationToDelete.value = null
  tasks.value = []
  pendingDocuments.value = []
  pendingVersions.value = []
  artifacts.value = []
  auditEvents.value = []
  gptAvailable.value = false
  collaborationAvailable.value = false
  answerMode.value = 'extract'
  draftArtifact.value = null
  slideArtifact.value = null
  collaborationRuns.value = {}
  mobileNavOpen.value = false
  navigate('assistant')
}

function signOut() {
  if (sessionState.value === 'ready') void logout()
  resetSession()
  loginError.value = ''
}

function enterDemo() {
  currentUser.value = null
  sessionState.value = 'demo'
  focusEntry.value = true
  navigate('assistant')
  docs.value = [...initialDocuments]
  tasks.value = [...initialTasks]
  docSources.value = [1, 2]
  messages.value = [
    { role: 'user', text: '出差报销需要哪些审批？' },
    { role: 'assistant', ...answerQuestion('出差报销需要哪些审批？', initialDocuments) }
  ]
}

type NavItem = { id: View; label: string; icon: typeof MessageSquareText }
const navMain: NavItem[] = [
  { id: 'assistant', label: '智能问答', icon: MessageSquareText },
  { id: 'library', label: '知识库', icon: BookOpenText },
  { id: 'documents', label: '部门会议室', icon: Users }
]
const navManage: NavItem[] = [
  { id: 'tasks', label: '我的任务', icon: LayoutList },
  { id: 'access', label: '权限概览', icon: ShieldCheck }
]
const labels: Record<View, string> = { assistant: '智能问答', library: '知识库', documents: '部门会议室', doc_editor: '文档草稿', slides: '演示文稿', tasks: '我的任务', access: '权限概览' }
const initialHash = location.hash.slice(1) as View
const currentView = ref<View>(initialHash in labels && initialHash !== 'slides' ? initialHash : 'assistant')
if (initialHash === 'slides') history.replaceState(null, '', '#assistant')
const focusEntry = ref(true)
const mobileNavOpen = ref(false)
const sidebarWidth = ref(240)
const sidebarResizing = ref(false)
const sidebarStorageKey = 'enterprise-agent-sidebar-width'
function clampSidebarWidth(width: number) {
  return Math.max(190, Math.min(width, 420, window.innerWidth - 500))
}
try {
  const savedWidth = Number(localStorage.getItem(sidebarStorageKey))
  if (savedWidth >= 230 && savedWidth <= 420) sidebarWidth.value = savedWidth
} catch { /* Local storage may be unavailable in private browsing. */ }
function setSidebarWidth(width: number) {
  sidebarWidth.value = clampSidebarWidth(width)
}
function persistSidebarWidth() {
  try { localStorage.setItem(sidebarStorageKey, String(sidebarWidth.value)) } catch { /* Keep the current width. */ }
}
function stopSidebarResize() {
  if (!sidebarResizing.value) return
  sidebarResizing.value = false
  window.removeEventListener('pointermove', moveSidebarResize)
  window.removeEventListener('pointerup', stopSidebarResize)
  window.removeEventListener('pointercancel', stopSidebarResize)
  persistSidebarWidth()
}
function moveSidebarResize(event: PointerEvent) {
  if (sidebarResizing.value) setSidebarWidth(event.clientX)
}
function startSidebarResize(event: PointerEvent) {
  if (event.button !== 0) return
  event.preventDefault()
  sidebarResizing.value = true
  window.addEventListener('pointermove', moveSidebarResize)
  window.addEventListener('pointerup', stopSidebarResize)
  window.addEventListener('pointercancel', stopSidebarResize)
}
function resizeSidebarByKey(event: KeyboardEvent) {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
  event.preventDefault()
  setSidebarWidth(event.key === 'Home' ? 190 : event.key === 'End' ? 420 : sidebarWidth.value + (event.key === 'ArrowRight' ? 20 : -20))
  persistSidebarWidth()
}
onUnmounted(stopSidebarResize)
const docs = ref<LibraryDocument[]>([])
const documentsBusy = ref(false)
const documentsError = ref('')
const tasks = ref<WorkTask[]>([])
const pendingDocuments = ref<PendingDocument[]>([])
const artifacts = ref<Artifact[]>([])
const artifactPage = ref(1)
const artifactPageSize = 6
type ArtifactStatusFilter = '全部状态' | '待确认' | '已完成' | '来源异常'
const artifactStatusOptions: ArtifactStatusFilter[] = ['全部状态', '待确认', '已完成', '来源异常']
const artifactSearch = ref('')
const artifactStatusFilter = ref<ArtifactStatusFilter>('全部状态')
function artifactStatus(item: Artifact): Exclude<ArtifactStatusFilter, '全部状态'> {
  if (item.source_status !== 'current') return '来源异常'
  return item.status === 'completed' ? '已完成' : '待确认'
}
const filteredArtifacts = computed(() => {
  const query = artifactSearch.value.trim().normalize('NFKC').toLocaleLowerCase()
  return artifacts.value.filter(item =>
    (artifactStatusFilter.value === '全部状态' || artifactStatus(item) === artifactStatusFilter.value)
    && `${item.title} ${item.goal} ${item.kind}`.normalize('NFKC').toLocaleLowerCase().includes(query))
})
const pagedArtifacts = computed(() => filteredArtifacts.value.slice(
  (artifactPage.value - 1) * artifactPageSize, artifactPage.value * artifactPageSize))
watch([artifactSearch, artifactStatusFilter], () => { artifactPage.value = 1 })
watch(artifacts, (items, previous) => {
  if (items[0]?.id !== previous[0]?.id) artifactPage.value = 1
})
watch(filteredArtifacts, items => {
  artifactPage.value = Math.min(artifactPage.value, Math.max(1, Math.ceil(items.length / artifactPageSize)))
})
const editingArtifactId = ref<string | null>(null)
const editingSourceId = ref<string | null>(null)
const selectedSourceIds = ref<string[]>([])
const editingArtifact = computed(() => artifacts.value.find(item => item.id === editingArtifactId.value) ?? null)
const editingSource = computed(() => docs.value.find(item => String(item.id) === selectedSourceIds.value[0]) ?? null)
const editableArtifacts = computed(() => artifacts.value.filter(item => item.status === 'pending' && item.source_status === 'current' && item.mode === 'standard'))
const editMenu = ref<HTMLDetailsElement | null>(null)
const fileSearchInput = ref<HTMLInputElement | null>(null)
const fileSearch = ref('')
const normalizedFileSearch = computed(() => fileSearch.value.trim().normalize('NFKC').toLocaleLowerCase())
const filteredEditableArtifacts = computed(() => editableArtifacts.value.filter(item =>
  `${item.title} ${item.goal} ${item.kind}`.normalize('NFKC').toLocaleLowerCase().includes(normalizedFileSearch.value)))
const filteredSourceDocs = computed(() => docs.value.filter(item =>
  `${item.title} ${item.type} ${item.area} ${item.owner} ${item.version}`.normalize('NFKC').toLocaleLowerCase().includes(normalizedFileSearch.value)))
type EditPreviewTarget = { kind: 'artifact' | 'source'; id: string; title: string }
const editPreviewTarget = ref<EditPreviewTarget | null>(null)
const editPreviewArtifact = ref<Artifact | null>(null)
const editPreviewDocument = ref<DocumentPreview | null>(null)
const editPreviewBusy = ref(false)
const editPreviewError = ref('')
let editPreviewSequence = 0
const editPreviewSelected = computed(() => editPreviewTarget.value?.kind === 'artifact'
  ? editingArtifactId.value === editPreviewTarget.value.id
  : !!editPreviewTarget.value && selectedSourceIds.value.includes(editPreviewTarget.value.id))
function closeEditPreview() {
  editPreviewSequence++
  editPreviewTarget.value = null
  editPreviewArtifact.value = null
  editPreviewDocument.value = null
  editPreviewBusy.value = false
  editPreviewError.value = ''
}
async function openEditPreview(kind: EditPreviewTarget['kind'], id: string, title: string) {
  const sequence = ++editPreviewSequence
  editPreviewTarget.value = { kind, id, title }
  editPreviewArtifact.value = null
  editPreviewDocument.value = null
  editPreviewError.value = ''
  editPreviewBusy.value = true
  if (editMenu.value) editMenu.value.open = false
  try {
    if (kind === 'artifact') {
      const item = await getArtifact(id)
      if (sequence !== editPreviewSequence) return
      if (item.status !== 'pending' || item.source_status !== 'current') throw new Error('草稿已变化，请刷新任务列表')
      editPreviewArtifact.value = item
    } else {
      const item = await getDocumentPreview(id)
      if (sequence !== editPreviewSequence) return
      editPreviewDocument.value = item
    }
  } catch (error) {
    if (sequence === editPreviewSequence) editPreviewError.value = error instanceof Error ? error.message : '文件预览失败'
  } finally {
    if (sequence === editPreviewSequence) editPreviewBusy.value = false
  }
}
function choosePreviewedFile() {
  const target = editPreviewTarget.value
  if (!target || editPreviewBusy.value || editPreviewError.value) return
  if (target.kind === 'artifact') selectEditArtifact(target.id)
  else selectEditSource(target.id)
  closeEditPreview()
}
function onEditMenuToggle(event: Event) {
  if (!(event.currentTarget as HTMLDetailsElement).open) {
    fileSearch.value = ''
    filePickerOpen.value = false
  }
}
const filePickerOpen = ref(false)
function openFilePicker() {
  filePickerOpen.value = true
  void nextTick(() => fileSearchInput.value?.focus())
}
function openUploadFromComposer() {
  if (editMenu.value) editMenu.value.open = false
  uploadOpen.value = true
}
function clearEditTarget() {
  editingArtifactId.value = null
  editingSourceId.value = null
  selectedSourceIds.value = []
  if (editMenu.value) editMenu.value.open = false
}
function selectEditArtifact(id: string) {
  if (editingArtifactId.value === id) clearEditTarget()
  else {
    editingArtifactId.value = id
    editingSourceId.value = null
    selectedSourceIds.value = []
    if (editMenu.value) editMenu.value.open = false
  }
}
function selectEditSource(id: string) {
  if (!selectedSourceIds.value.includes(id) && selectedSourceIds.value.length >= 10) {
    notify('一次最多选择 10 份文件')
    return
  }
  selectedSourceIds.value = selectedSourceIds.value.includes(id)
    ? selectedSourceIds.value.filter(value => value !== id)
    : [...selectedSourceIds.value, id].slice(0, 10)
  editingSourceId.value = selectedSourceIds.value.length === 1 ? selectedSourceIds.value[0] : null
  editingArtifactId.value = null
}
const pendingVersions = ref<PendingVersion[]>([])
const auditEvents = ref<AuditEvent[]>([])
const auditBusy = ref(false)
const auditError = ref('')
const conversations = ref<ConversationSummary[]>([])
const activeConversationId = ref<string | null>(null)
const conversationLoading = ref(false)
let conversationLoadSequence = 0
let conversationListSequence = 0
const conversationToDelete = ref<ConversationSummary | null>(null)
const conversationDeleteBusy = ref(false)
const draftArtifact = ref<Artifact | null>(null)
const slideArtifact = ref<Artifact | null>(null)
const collaborationRuns = ref<Record<string, CollaborationRun>>({})
const activeCollaborationId = ref<string | null>(null)
const workBusy = ref(false)
const questionBusy = ref(false)
const gptAvailable = ref(false)
const collaborationAvailable = ref(false)
const onlineSlideImagesAvailable = ref(false)
const reflectionAvailable = ref(false)
const answerMode = ref<'extract' | 'gpt'>('extract')
const toast = ref('')
let toastTimer: ReturnType<typeof setTimeout> | undefined
const selectedDoc = ref<LibraryDocument | null>(null)
const modelUseStatus = ref<ModelUseStatus | null>(null)
const modelUseStatusError = ref(false)
const modelUseBusy = ref(false)
const modelUseAcknowledged = ref(false)
const selectedModelUseStatuses = ref<Record<string, ModelUseStatus | null>>({})
let selectedModelUseSequence = 0
const selectedSensitiveDocs = computed(() => selectedSourceIds.value
  .map(id => docs.value.find(doc => String(doc.id) === id))
  .filter((doc): doc is LibraryDocument => !!doc && doc.visibility === '机密'))
const selectedApprovalDocument = computed(() => selectedSensitiveDocs.value.find(doc => {
  const status = selectedModelUseStatuses.value[`${doc.id}:${doc.version}`]
  return status?.approval_required && !status.approved
}) ?? selectedSensitiveDocs.value.find(doc => !selectedModelUseStatuses.value[`${doc.id}:${doc.version}`]) ?? null)
const selectedApprovalStatus = computed(() => selectedApprovalDocument.value
  ? selectedModelUseStatuses.value[`${selectedApprovalDocument.value.id}:${selectedApprovalDocument.value.version}`]
  : undefined)
const originalBusy = ref(false)
const versionFile = ref<File | null>(null)
const versionBusy = ref(false)
const uploadOpen = ref(false)
const selectedFile = ref<File | null>(null)
const uploadName = ref('')
const uploadArea = ref<LibraryDocument['area']>('制度规范')
const uploadVisibility = ref<LibraryDocument['visibility']>('内部公开')
const search = ref('')
const categoryOptions = ['全部分类', '制度规范', '产品资料', '项目空间'] as const
const visibilityOptions = ['全部权限', '内部公开', '部门受限', '机密'] as const
const category = ref<(typeof categoryOptions)[number]>('全部分类')
const visibility = ref<(typeof visibilityOptions)[number]>('全部权限')

async function refreshDocuments() {
  if (sessionState.value !== 'ready') return
  const tokenAtStart = savedToken()
  documentsBusy.value = true
  documentsError.value = ''
  try {
    const visibleDocuments = await listDocuments()
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
    docs.value = visibleDocuments
    const visibleIds = new Set(docs.value.map(document => document.id))
    if (selectedDoc.value && !visibleIds.has(selectedDoc.value.id)) selectedDoc.value = null
    selectedSourceIds.value = selectedSourceIds.value.filter(id => docs.value.some(doc => String(doc.id) === id))
    editingSourceId.value = selectedSourceIds.value.length === 1 ? selectedSourceIds.value[0] : null
    docSources.value = docSources.value.filter(id => visibleIds.has(id))
  } catch (error) {
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
    docs.value = []
    documentsError.value = error instanceof Error ? error.message : '资料加载失败'
    if (!savedToken()) sessionState.value = 'login'
  } finally {
    documentsBusy.value = false
  }
}

async function refreshWorkspace() {
  if (sessionState.value !== 'ready') return
  const tokenAtStart = savedToken()
  try {
    const [pending, versions, saved] = await Promise.all([listPendingDocuments(), listPendingVersions(), listArtifacts()])
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
    pendingDocuments.value = pending
    pendingVersions.value = versions
    artifacts.value = saved
    if (editingArtifactId.value && !editableArtifacts.value.some(item => item.id === editingArtifactId.value)) editingArtifactId.value = null
    tasks.value = saved.map(item => ({
      id: item.id, title: item.title, type: item.kind === 'pptx' ? '演示文稿' : '文档整理',
      sources: item.source_ids.length, updated: '已保存', status: item.status === 'completed' ? '已完成' : '待核对'
    }))
  } catch (error) {
    if (sessionState.value === 'ready' && tokenAtStart === savedToken()) {
      tasks.value = []
      pendingDocuments.value = []
      pendingVersions.value = []
      artifacts.value = []
      editingArtifactId.value = null
      notify(error instanceof Error ? error.message : '任务加载失败')
    }
  }
}

async function refreshAuditEvents() {
  if (sessionState.value !== 'ready' || currentUser.value?.role !== 'system_admin') return
  const tokenAtStart = savedToken()
  auditBusy.value = true
  auditError.value = ''
  try {
    const events = await listAuditEvents()
    if (sessionState.value === 'ready' && tokenAtStart === savedToken()) auditEvents.value = events
  } catch (error) {
    if (sessionState.value === 'ready' && tokenAtStart === savedToken()) {
      auditEvents.value = []
      auditError.value = error instanceof Error ? error.message : '操作记录加载失败'
    }
  } finally {
    auditBusy.value = false
  }
}

const auditActionLabels: Record<string, string> = {
  'auth.login': '登录', 'auth.logout': '退出登录',
  'document.upload': '上传资料', 'document.publish': '发布资料',
  'document.model_use.approve': '批准模型使用', 'document.model_use.revoke': '撤销模型使用',
  'document.original.download': '下载资料原件',
  'document.deny': '拒绝访问', 'document.allow': '恢复访问',
  'artifact.create': '创建文件任务', 'artifact.confirm': '确认文件任务',
  'artifact.download': '下载文件'
}

async function refreshCapabilities() {
  if (sessionState.value !== 'ready') return
  const tokenAtStart = savedToken()
  try {
    const capabilities = await getCapabilities()
    if (sessionState.value === 'ready' && tokenAtStart === savedToken()) {
      gptAvailable.value = capabilities.gpt_quotes
      collaborationAvailable.value = capabilities.collaboration
      onlineSlideImagesAvailable.value = capabilities.online_slide_images
      reflectionAvailable.value = capabilities.reflection
      if (!capabilities.gpt_quotes) answerMode.value = 'extract'
    }
  } catch {
    if (sessionState.value === 'ready' && tokenAtStart === savedToken()) {
      gptAvailable.value = false
      collaborationAvailable.value = false
      onlineSlideImagesAvailable.value = false
      reflectionAvailable.value = false
      answerMode.value = 'extract'
    }
  }
}

function resumeArtifact(item: Artifact, loadRun = true) {
  preparedQuestion.value = null
  if (item.source_status === 'stale') {
    notify('来源资料版本已变化，请重新创建任务')
    return
  }
  if (item.source_status === 'unverified') notify('此任务创建时未记录来源版本，请核对资料后使用')
  if (loadRun) void refreshCollaborationRun(item)
  if (item.kind === 'docx') {
    draftArtifact.value = item
    docMode.value = item.mode === 'comparison' ? '对比' : '摘要'
    syncReviewEdits(item)
    syncNoteEdits(item)
    draftTitle.value = item.title
    draftGoal.value = item.goal
    docSources.value = [...item.source_ids]
    if (item.mode === 'comparison') comparisonTopics.value = item.outline.join('\n')
    outline.value = [...item.outline]
    draftReady.value = true
    navigate('doc_editor')
  } else {
    slideArtifact.value = item
    syncNoteEdits(item)
    slideOutline.value = [...item.outline]
    slideIndex.value = 0
    slideReady.value = true
    navigate('slides')
  }
}

async function refreshCollaborationRun(item: Artifact) {
  if (sessionState.value !== 'ready' || item.source_status !== 'current') return
  const tokenAtStart = savedToken()
  try {
    const run = await getCollaborationRun(item.id)
    if (tokenAtStart === savedToken()) collaborationRuns.value[item.id] = run
  } catch {
    if (tokenAtStart === savedToken()) delete collaborationRuns.value[item.id]
  }
}

function collaborationRetryExhausted(item: Artifact | null): boolean {
  if (!item) return false
  const run = collaborationRuns.value[item.id]
  return run?.status === 'failed' && run.draft_token === item.draft_token && !run.can_retry
}

function openTask(task: WorkTask) {
  const saved = artifacts.value.find(item => item.id === task.id)
  if (sessionState.value === 'ready' && saved) resumeArtifact(saved)
  else navigate('assistant')
}

async function approveDocument(id: string | number) {
  try {
    await publishDocument(id)
    await Promise.all([refreshDocuments(), refreshWorkspace()])
    notify('资料已发布')
  } catch (error) { notify(error instanceof Error ? error.message : '发布失败') }
}

async function submitVersion() {
  if (!selectedDoc.value || !versionFile.value || versionBusy.value) return
  versionBusy.value = true
  try {
    await uploadDocumentVersion(selectedDoc.value.id, versionFile.value)
    versionFile.value = null
    selectedDoc.value = null
    await refreshWorkspace()
    notify('新版本已提交审核，现有资料仍可使用')
  } catch (error) { notify(error instanceof Error ? error.message : '提交新版本失败') }
  finally { versionBusy.value = false }
}

async function approveVersion(id: string) {
  try {
    await publishDocumentVersion(id)
    await Promise.all([refreshDocuments(), refreshWorkspace()])
    notify('新版本已发布，旧任务需核对来源')
  } catch (error) { notify(error instanceof Error ? error.message : '发布新版本失败') }
}

async function downloadOriginal() {
  if (!selectedDoc.value?.has_original || originalBusy.value) return
  originalBusy.value = true
  try {
    await downloadDocumentOriginal(selectedDoc.value.id, selectedDoc.value.version)
    notify('原件已下载')
  } catch (error) {
    notify(error instanceof Error ? error.message : '原件下载失败')
    selectedDoc.value = null
    void refreshDocuments()
  } finally { originalBusy.value = false }
}

watch(selectedDoc, async (document) => {
  if (!document || sessionState.value !== 'ready' || document.excerpt) return
  try {
    const detail = await getDocument(document.id)
    if (selectedDoc.value?.id === document.id) selectedDoc.value = detail
  } catch (error) {
    selectedDoc.value = null
    notify(error instanceof Error ? error.message : '资料不可访问')
    void refreshDocuments()
  }
})

async function refreshSelectedModelUseStatuses() {
  const sequence = ++selectedModelUseSequence
  selectedModelUseStatuses.value = {}
  if (sessionState.value !== 'ready' || !selectedSensitiveDocs.value.length) return
  const tokenAtStart = savedToken()
  const documents = [...selectedSensitiveDocs.value]
  const statuses = await Promise.all(documents.map(doc => getModelUseStatus(doc.id).catch(() => null)))
  if (sequence !== selectedModelUseSequence || tokenAtStart !== savedToken() || sessionState.value !== 'ready') return
  selectedModelUseStatuses.value = Object.fromEntries(documents.map((doc, index) => [
    `${doc.id}:${doc.version}`,
    statuses[index]?.version === doc.version ? statuses[index] : null
  ]))
}
watch(() => `${sessionState.value}:${selectedSensitiveDocs.value.map(doc => `${doc.id}:${doc.version}`).join('|')}`,
  () => { void refreshSelectedModelUseStatuses() })

async function refreshSelectedDocModelUseStatus() {
  const document = selectedDoc.value
  if (!document || document.visibility !== '机密' || sessionState.value !== 'ready') return
  modelUseStatus.value = null
  modelUseStatusError.value = false
  const tokenAtStart = savedToken()
  try {
    const status = await getModelUseStatus(document.id)
    if (selectedDoc.value?.id === document.id && selectedDoc.value?.version === document.version &&
        tokenAtStart === savedToken()) {
      modelUseStatus.value = status.version === document.version ? status : null
      modelUseStatusError.value = status.version !== document.version
    }
  } catch {
    if (selectedDoc.value?.id === document.id && selectedDoc.value?.version === document.version &&
        tokenAtStart === savedToken()) modelUseStatusError.value = true
  }
}

watch(() => `${sessionState.value}:${selectedDoc.value?.id ?? ''}:${selectedDoc.value?.version ?? ''}`, () => {
  modelUseStatus.value = null
  modelUseStatusError.value = false
  modelUseAcknowledged.value = false
  void refreshSelectedDocModelUseStatus()
})

async function updateModelUseApproval(approve: boolean) {
  const document = selectedDoc.value
  if (!document || modelUseBusy.value || (approve && !modelUseAcknowledged.value)) return
  modelUseBusy.value = true
  try {
    await setModelUseApproval(document.id, document.version, approve)
    notify(approve ? '已批准当前版本用于 AI 处理' : '已撤销当前版本的 AI 处理许可')
    if (selectedDoc.value?.id === document.id) {
      modelUseAcknowledged.value = false
      selectedModelUseSequence++
      await refreshSelectedDocModelUseStatus()
      selectedModelUseStatuses.value[`${document.id}:${document.version}`] = modelUseStatus.value
    }
  } catch (error) {
    notify(error instanceof Error ? error.message : '审批操作失败')
  } finally { modelUseBusy.value = false }
}


function notify(message: string) {
  toast.value = message
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => { toast.value = '' }, 3500)
}
function navigate(view: View) {
  if (view === 'slides' && !slideArtifact.value) view = 'assistant'
  if (view !== 'assistant') focusEntry.value = false
  currentView.value = view
  history.replaceState(null, '', `#${view}`)
  mobileNavOpen.value = false
  if (view === 'library') void refreshDocuments()
  if (view === 'access') void refreshAuditEvents()
}
function selectMainNav(view: View) {
  navigate(view)
}
window.addEventListener('hashchange', () => {
  const hash = location.hash.slice(1) as View
  if (hash in labels) navigate(hash)
})

const filteredDocs = computed(() => docs.value.filter(doc =>
  (category.value === '全部分类' || doc.area === category.value) &&
  (visibility.value === '全部权限' || doc.visibility === visibility.value) &&
  `${doc.title} ${doc.owner} ${doc.excerpt}`.toLowerCase().includes(search.value.trim().toLowerCase())
))
const libraryPage = ref(1)
const libraryPageSize = 10
const pagedDocs = computed(() => filteredDocs.value.slice(
  (libraryPage.value - 1) * libraryPageSize, libraryPage.value * libraryPageSize))
watch([search, category, visibility], () => { libraryPage.value = 1 })
watch(filteredDocs, items => {
  libraryPage.value = Math.min(libraryPage.value, Math.max(1, Math.ceil(items.length / libraryPageSize)))
})
const scopedDocs = computed(() => docs.value)
const categoryMenu = ref<HTMLDetailsElement | null>(null)
const visibilityMenu = ref<HTMLDetailsElement | null>(null)
function selectCategory(value: typeof category.value) {
  category.value = value
  if (categoryMenu.value) {
    categoryMenu.value.open = false
    categoryMenu.value.querySelector('summary')?.focus()
  }
}
function selectVisibility(value: typeof visibility.value) {
  visibility.value = value
  if (visibilityMenu.value) {
    visibilityMenu.value.open = false
    visibilityMenu.value.querySelector('summary')?.focus()
  }
}
function closeScopeMenu(event: PointerEvent) {
  if (editMenu.value && !editMenu.value.contains(event.target as Node)) editMenu.value.open = false
  if (categoryMenu.value && !categoryMenu.value.contains(event.target as Node)) categoryMenu.value.open = false
  if (visibilityMenu.value && !visibilityMenu.value.contains(event.target as Node)) visibilityMenu.value.open = false
}
onMounted(() => document.addEventListener('pointerdown', closeScopeMenu))
onUnmounted(() => document.removeEventListener('pointerdown', closeScopeMenu))
type RetryRequest = { question: string; area: string | null; mode: 'extract' | 'gpt'; conversationId: string | null; workflowRunId: string | null; taskRequestId: string; target?: { artifact_id: string } | { source_document_id: string } | { selected_document_ids: string[] }; presentationBrief?: PresentationBrief }
type MessageTarget = { kind: 'document' | 'artifact'; id: string } | { kind: 'documents'; ids: string[] }
type Message = { role: 'user' | 'assistant'; text?: string; target?: MessageTarget; paragraphs?: string[]; citations?: LibraryDocument[]; edit?: EditProposal | null; clarification?: Clarification | null; answerStatus?: string; documentRequested?: boolean; draftError?: string; createdArtifactId?: string | null; createdArtifactTitle?: string | null; mode?: 'extract' | 'gpt' | 'general' | 'file_access' | 'artifact_edit' | 'file_answer' | 'ppt_draft' | 'demo'; error?: boolean; streaming?: boolean; progressStage?: 'retrieving' | 'answering' | 'comparing' | 'planning' | 'generating' | 'streaming'; progressCompleted?: number; progressTotal?: number; retry?: RetryRequest }
function displayedParagraphs(message: Message): string[] {
  const paragraphs = message.paragraphs ?? []
  if (message.mode !== 'ppt_draft' || !message.createdArtifactId ||
      !paragraphs[0]?.startsWith('PPT 提纲已保存')) return paragraphs
  const item = slideArtifact.value?.id === message.createdArtifactId ? slideArtifact.value
    : artifacts.value.find(artifact => artifact.id === message.createdArtifactId)
  return item?.collaboration_trace.length
    ? [`PPT 初稿已生成，共 ${item.outline.length} 页。请逐页核对内容、来源和配图后导出。`]
    : paragraphs
}
const answerProgressLabels = { retrieving: '正在检索所选文件', answering: '正在整理文件回答', comparing: '正在归纳文件异同', planning: '正在设计 PPT 结构', generating: '正在生成 PPT 初稿', streaming: '正在输出回答' }
function answerProgressText(message: Message): string {
  if (!message.progressStage) return '正在思考'
  const label = answerProgressLabels[message.progressStage]
  return message.progressStage === 'answering' && message.progressCompleted !== undefined && message.progressTotal !== undefined
    ? `${label} ${message.progressCompleted}/${message.progressTotal}` : label
}
const messages = ref<Message[]>([])
const composingAnswerKey = ref<string | null>(null)
const clarificationIndex = ref<number | null>(null)
const clarificationValue = ref('')
const activeClarification = computed(() => clarificationIndex.value === null ? null : messages.value[clarificationIndex.value]?.clarification ?? null)
function openClarification(index: number) { clarificationValue.value = ''; clarificationIndex.value = index }
function closeClarification() { clarificationIndex.value = null; clarificationValue.value = '' }
async function submitClarification() {
  const clarification = activeClarification.value
  const value = clarificationValue.value.trim()
  if (!clarification || !value || questionBusy.value || conversationLoading.value) return
  if (clarification.input_type === 'number' && (!Number.isFinite(Number(value)) || Number(value) < 0 || Number(value) > 100)) return
  if (clarification.input_type === 'select' && !clarification.options.includes(value)) return
  closeClarification()
  const original = clarification.original_question.slice(0, 900)
  await ask(`${original}（我的${clarification.field}是${value}${clarification.unit}）`)
}
const messageList = ref<HTMLElement | null>(null)
let messageScrollFrame = 0
function followLatestMessage() {
  if (messageScrollFrame) return
  messageScrollFrame = requestAnimationFrame(() => {
    messageScrollFrame = 0
    if (messageList.value) messageList.value.scrollTop = messageList.value.scrollHeight
  })
}
watch(messages, followLatestMessage, { deep: true, flush: 'post' })
onUnmounted(() => { if (messageScrollFrame) cancelAnimationFrame(messageScrollFrame) })
const question = ref('')
const pptDialogOpen = ref(false)
const pptFilePickerOpen = ref(false)
const pptFileSearch = ref('')
const pptSubmitting = ref(false)
const pptSubmitError = ref('')
const pptPurpose = ref('项目汇报')
const pptAudience = ref('部门同事')
const pptFocus = ref('')
const pptPageCount = ref('auto')
const pptTheme = ref<'brief' | 'strategy'>('brief')
const pptFilteredDocs = computed(() => {
  const query = pptFileSearch.value.trim().normalize('NFKC').toLocaleLowerCase()
  return docs.value.filter(item =>
    `${item.title} ${item.type} ${item.area}`.normalize('NFKC').toLocaleLowerCase().includes(query))
})
function closePptDialog() {
  if (pptSubmitting.value) return
  pptDialogOpen.value = false
  pptFilePickerOpen.value = false
  pptFileSearch.value = ''
  pptSubmitError.value = ''
}
function openPptDialog() {
  if (questionBusy.value || conversationLoading.value) return
  pptFocus.value = question.value.trim() || pptFocus.value
  pptFilePickerOpen.value = false
  pptSubmitError.value = ''
  pptDialogOpen.value = true
}
async function submitPptDialog() {
  if (!selectedSourceIds.value.length || pptSubmitting.value || questionBusy.value || conversationLoading.value) return
  const purpose = pptPurpose.value.trim()
  const audience = pptAudience.value.trim()
  const focus = pptFocus.value.trim()
  if (purpose.length < 2 || audience.length < 2 || focus.length < 2) return
  const brief: PresentationBrief = { purpose, audience, focus,
    page_count: pptPageCount.value === 'auto' ? null : Number(pptPageCount.value), theme: pptTheme.value }
  pptSubmitError.value = ''
  pptSubmitting.value = true
  try {
    await ask(`请根据所选文件制作 PPT。用途：${purpose}；受众：${audience}；重点：${focus}；页数：${brief.page_count ?? '自动'}；风格：${brief.theme === 'strategy' ? '战略汇报' : '简洁汇报'}。`, brief)
    if (messages.value.at(-1)?.createdArtifactId) {
      pptDialogOpen.value = false
      pptFilePickerOpen.value = false
      pptFocus.value = ''
    } else {
      pptSubmitError.value = '生成未完成，配置已保留。请检查会话中的错误信息后重试。'
    }
  } catch {
    pptSubmitError.value = '生成未完成，配置已保留，请重试。'
  } finally {
    pptSubmitting.value = false
  }
}
const questionInput = ref<HTMLTextAreaElement | null>(null)
const enterpriseName = computed(() => currentUser.value?.org_id === 'demo-org' || sessionState.value === 'demo'
  ? '星图科技' : currentUser.value?.org_id || '企业空间')
watch(question, () => {
  void nextTick(() => {
    const input = questionInput.value
    if (!input) return
    input.style.height = 'auto'
    input.style.height = `${Math.min(input.scrollHeight, 180)}px`
  })
})
function prepareQuickAction(action: 'summary' | 'compare' | 'ppt' | 'knowledge') {
  if (action === 'ppt') { openPptDialog(); return }
  if (action === 'knowledge') {
    question.value = '请根据企业知识库回答：'
  } else {
    question.value = action === 'summary' ? '请总结所选文件，提炼核心结论和行动项。'
      : action === 'compare' ? '请对比所选文件的主要内容、差异和冲突。'
      : '请根据所选文件生成一份项目汇报 PPT 初稿。'
  }
  void nextTick(() => {
    if (action !== 'knowledge' && sessionState.value === 'ready' && !selectedSourceIds.value.length && editMenu.value) {
      editMenu.value.open = true
      openFilePicker()
    }
    else questionInput.value?.focus()
  })
}
let answerAbort: AbortController | null = null
function conversationStorageKey(): string | null {
  return currentUser.value ? `enterprise-agent-active:${currentUser.value.org_id}:${currentUser.value.user_id}` : null
}
function pendingAnswerKey(): string | null {
  return currentUser.value ? `enterprise-agent-pending:${currentUser.value.org_id}:${currentUser.value.user_id}` : null
}
function savePendingAnswer(retry: RetryRequest) {
  const key = pendingAnswerKey()
  if (key && retry.workflowRunId) sessionStorage.setItem(key, JSON.stringify(retry))
}
function clearPendingAnswer(runId?: string | null) {
  const key = pendingAnswerKey()
  if (!key) return
  if (!runId || readPendingAnswer()?.workflowRunId === runId) sessionStorage.removeItem(key)
}
function readPendingAnswer(): RetryRequest | null {
  const key = pendingAnswerKey()
  if (!key) return null
  try {
    const value = JSON.parse(sessionStorage.getItem(key) ?? 'null') as Partial<RetryRequest> | null
    if (!value || value.mode !== 'extract' || typeof value.question !== 'string' || !value.question.trim() ||
        typeof value.workflowRunId !== 'string' || !value.workflowRunId ||
        (value.area !== null && typeof value.area !== 'string') ||
        (value.conversationId !== null && typeof value.conversationId !== 'string')) return null
    return { ...value, taskRequestId: value.taskRequestId || crypto.randomUUID() } as RetryRequest
  } catch { return null }
}
function citationDocuments(citations: Citation[]): LibraryDocument[] {
  return citations.map(citation => {
    const document = docs.value.find(doc => String(doc.id) === citation.document_id)
    return document ? { ...document, page: citation.location, excerpt: citation.excerpt ?? document.excerpt } : null
  }).filter((doc): doc is LibraryDocument => doc !== null)
}
function targetFromAnswer(answer: { status: string; target_document_id?: string | null;
  target_artifact_id?: string | null; target_documents?: { id: string; version: string }[];
  citations?: Citation[] }, mode: string): MessageTarget | undefined {
  if (answer.status === 'source_unavailable') return undefined
  if (answer.target_documents?.length) return { kind: 'documents', ids: answer.target_documents.map(item => item.id) }
  if (answer.target_document_id) return { kind: 'document', id: answer.target_document_id }
  if (answer.target_artifact_id) return { kind: 'artifact', id: answer.target_artifact_id }
  // Older file-answer turns stored their selected file only in the citation.
  if (mode === 'file_answer' && answer.citations?.length === 1)
    return { kind: 'document', id: answer.citations[0].document_id }
  return undefined
}
function targetFromRetry(retry: RetryRequest): MessageTarget | undefined {
  if (retry.target && 'selected_document_ids' in retry.target)
    return { kind: 'documents', ids: retry.target.selected_document_ids }
  if (retry.target && 'source_document_id' in retry.target)
    return { kind: 'document', id: retry.target.source_document_id }
  if (retry.target && 'artifact_id' in retry.target)
    return { kind: 'artifact', id: retry.target.artifact_id }
  return undefined
}
function targetLabel(target: MessageTarget): string {
  if (target.kind === 'documents') return target.ids.map(id =>
    docs.value.find(item => String(item.id) === id)?.title ?? '所选文件').join('、')
  return target.kind === 'document'
    ? docs.value.find(item => String(item.id) === target.id)?.title ?? '所选文件'
    : artifacts.value.find(item => item.id === target.id)?.title ?? '所选草稿'
}
function targetType(target: MessageTarget): string {
  if (target.kind === 'documents') return `${target.ids.length} 份文件`
  return target.kind === 'document'
    ? docs.value.find(item => String(item.id) === target.id)?.type ?? '文件'
    : artifacts.value.find(item => item.id === target.id)?.kind.toUpperCase() ?? '草稿'
}
async function refreshConversations() {
  if (sessionState.value !== 'ready') return
  const tokenAtStart = savedToken()
  const listSequence = ++conversationListSequence
  try {
    const items = await listConversations()
    if (sessionState.value === 'ready' && tokenAtStart === savedToken() && listSequence === conversationListSequence)
      conversations.value = items
  } catch {
    if (sessionState.value === 'ready' && tokenAtStart === savedToken() && listSequence === conversationListSequence)
      notify('会话列表加载失败')
  }
}
async function restoreActiveConversation() {
  const tokenAtStart = savedToken()
  const userAtStart = currentUser.value?.user_id
  try {
    const items = await listConversations()
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken() || userAtStart !== currentUser.value?.user_id) return
    conversations.value = items
    const key = conversationStorageKey()
    const saved = key ? sessionStorage.getItem(key) : null
    if (saved !== 'new') {
      const target = items.find(item => item.id === saved) ?? items[0]
      if (target) await openConversation(target.id, true)
    }
    await restorePendingAnswer(tokenAtStart, userAtStart)
  } catch {
    if (sessionState.value === 'ready') notify('会话恢复失败')
  }
}
async function restorePendingAnswer(tokenAtStart: string | null, userAtStart: string | undefined) {
  const retry = readPendingAnswer()
  if (!retry?.workflowRunId) return
  try {
    const result = await getWorkflowConversation(retry.workflowRunId)
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken() || userAtStart !== currentUser.value?.user_id) return
    if (result.conversation_id) {
      if (await openConversation(result.conversation_id, true)) clearPendingAnswer(retry.workflowRunId)
    } else if (retry.conversationId === activeConversationId.value) {
      messages.value.push({ role: 'user', text: retry.question,
        target: targetFromRetry(retry) }, {
        role: 'assistant', mode: retry.mode, error: true, retry,
        paragraphs: ['回答中断，请重试'], citations: [] })
    } else {
      clearPendingAnswer(retry.workflowRunId)
    }
  } catch {
    if (sessionState.value === 'ready') notify('未完成回答状态暂不可查，请刷新重试')
  }
}
async function openConversation(id: string, preservePending = false): Promise<boolean> {
  if (sessionState.value !== 'ready' || questionBusy.value) return false
  conversationSyncSequence++
  const tokenAtStart = savedToken()
  const loadSequence = ++conversationLoadSequence
  conversationLoading.value = true
  try {
    const [detail, visibleDocuments] = await Promise.all([getConversation(id), listDocuments()])
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken() || loadSequence !== conversationLoadSequence) return false
    if (!preservePending) clearPendingAnswer()
    docs.value = visibleDocuments
    activeConversationId.value = id
    const key = conversationStorageKey()
    if (key) sessionStorage.setItem(key, id)
    messages.value = detail.turns.flatMap(turn => [
      { role: 'user' as const, text: turn.question,
        target: targetFromAnswer(turn.answer, turn.mode) },
      { role: 'assistant' as const, mode: turn.mode, answerStatus: turn.answer.status, paragraphs: turn.answer.paragraphs,
        citations: citationDocuments(turn.answer.citations), edit: turn.answer.edit, clarification: turn.answer.clarification,
        documentRequested: turn.answer.document_requested, createdArtifactId: turn.answer.created_artifact_id,
        createdArtifactTitle: turn.answer.created_artifact_title }
    ])
    focusEntry.value = false
    mobileNavOpen.value = false
    navigate('assistant')
    return true
  } catch (error) {
    if (loadSequence === conversationLoadSequence && sessionState.value === 'ready')
      notify(error instanceof Error ? error.message : '会话加载失败')
    return false
  } finally {
    if (loadSequence === conversationLoadSequence) conversationLoading.value = false
  }
}
async function syncActiveConversation(id: string) {
  if (sessionState.value !== 'ready' || questionBusy.value || conversationLoading.value || activeConversationId.value !== id) return
  const scope = conversationScope()
  const token = savedToken()
  const sequence = ++conversationSyncSequence
  try {
    const detail = await getConversation(id)
    if (scope !== conversationScope() || token !== savedToken() || sequence !== conversationSyncSequence ||
        sessionState.value !== 'ready' || questionBusy.value || activeConversationId.value !== id) return
    messages.value = detail.turns.flatMap(turn => [
      { role: 'user' as const, text: turn.question,
        target: targetFromAnswer(turn.answer, turn.mode) },
      { role: 'assistant' as const, mode: turn.mode, answerStatus: turn.answer.status, paragraphs: turn.answer.paragraphs,
        citations: citationDocuments(turn.answer.citations), edit: turn.answer.edit, clarification: turn.answer.clarification,
        documentRequested: turn.answer.document_requested, createdArtifactId: turn.answer.created_artifact_id,
        createdArtifactTitle: turn.answer.created_artifact_title }
    ])
  } catch {
    // A concurrent delete is resolved by the next focus refresh or delete event.
  }
}
async function confirmDeleteConversation() {
  const target = conversationToDelete.value
  if (!target || conversationDeleteBusy.value || questionBusy.value || conversationLoading.value) return
  const tokenAtStart = savedToken()
  conversationDeleteBusy.value = true
  try {
    await deleteConversation(target.id)
    if (sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
    conversationListSequence++
    conversations.value = conversations.value.filter(item => item.id !== target.id)
    if (readPendingAnswer()?.conversationId === target.id) clearPendingAnswer()
    if (activeConversationId.value === target.id) newChat()
    publishConversationSync('delete', target.id)
    conversationToDelete.value = null
    notify('会话已删除')
    void refreshConversations()
  } catch (error) {
    if (sessionState.value === 'ready') notify(error instanceof Error ? error.message : '删除会话失败')
  } finally { conversationDeleteBusy.value = false }
}
async function ask(value = question.value, presentationBrief?: PresentationBrief) {
  const trimmed = value.trim()
  if (!trimmed || questionBusy.value || conversationLoading.value) return
  focusEntry.value = false
  const messageTarget: MessageTarget | undefined = selectedSourceIds.value.length > 1
    ? { kind: 'documents', ids: [...selectedSourceIds.value] }
    : editingSourceId.value ? { kind: 'document', id: editingSourceId.value }
    : editingArtifactId.value ? { kind: 'artifact', id: editingArtifactId.value } : undefined
  messages.value.push({ role: 'user', text: trimmed, target: messageTarget })
  if (editMenu.value) editMenu.value.open = false
  question.value = ''
  if (sessionState.value === 'demo') {
    messages.value.push({ role: 'assistant', mode: 'demo', ...answerQuestion(trimmed, scopedDocs.value) })
    return
  }
  clearPendingAnswer()
  const target = editingArtifactId.value ? { artifact_id: editingArtifactId.value } :
    selectedSourceIds.value.length > 1 ? { selected_document_ids: [...selectedSourceIds.value] } :
      editingSourceId.value ? { source_document_id: editingSourceId.value } : undefined
  const retry: RetryRequest = { question: trimmed, area: null,
    mode: answerMode.value, conversationId: activeConversationId.value, workflowRunId: null,
    taskRequestId: crypto.randomUUID(), target, presentationBrief }
  const replyIndex = messages.value.length
  messages.value.push({ role: 'assistant', mode: retry.mode, paragraphs: [''], citations: [], streaming: true, retry })
  await sendAnswer(replyIndex, retry)
}
async function applyChatEdit(index: number, proposal: EditProposal) {
  if (questionBusy.value || proposal.status !== 'pending') return
  questionBusy.value = true
  try {
    await confirmArtifactEdit(proposal.id)
    if (messages.value[index]?.edit?.id === proposal.id) messages.value[index].edit = { ...proposal, status: 'applied' }
    await refreshWorkspace()
    notify('修改已保存到待确认草稿')
  } catch (error) { notify(error instanceof Error ? error.message : '保存修改失败') }
  finally { questionBusy.value = false }
}
async function retryAnswer(replyIndex: number) {
  if (questionBusy.value || conversationLoading.value) return
  const retry = messages.value[replyIndex]?.retry
  if (!retry) return
  messages.value[replyIndex] = { role: 'assistant', mode: retry.mode, paragraphs: [''], citations: [], streaming: true, retry }
  await sendAnswer(replyIndex, retry)
}
async function sendAnswer(replyIndex: number, retry: RetryRequest) {
  questionBusy.value = true
  const tokenAtStart = savedToken()
  const controller = new AbortController()
  answerAbort = controller
  try {
    await streamConversationAnswer(retry.question, retry.area, retry.mode,
      retry.conversationId, event => {
        if (answerAbort !== controller || sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
        if (event.type === 'meta') {
          retry.workflowRunId = event.workflow_run_id
          if (retry.workflowRunId) savePendingAnswer(retry)
          if (event.intent === 'general' && messages.value[replyIndex - 1]?.role === 'user')
            messages.value[replyIndex - 1] = { ...messages.value[replyIndex - 1], target: undefined }
          messages.value[replyIndex] = { ...messages.value[replyIndex], mode: event.intent === 'general' ? 'general' : event.intent === 'file_access' ? 'file_access' : event.intent === 'file_answer' ? 'file_answer' : event.intent === 'edit' ? 'artifact_edit' : event.intent === 'ppt_draft' ? 'ppt_draft' : retry.mode, retry: { ...retry } }
        } else if (event.type === 'progress') {
          messages.value[replyIndex] = { ...messages.value[replyIndex], progressStage: event.stage,
            progressCompleted: event.completed, progressTotal: event.total }
        } else if (event.type === 'delta') {
          const previous = messages.value[replyIndex]
          messages.value[replyIndex] = { ...previous, progressStage: previous.progressStage ? 'streaming' : undefined,
            paragraphs: [(previous.paragraphs?.[0] ?? '') + event.text] }
        } else if (event.type === 'done') {
          clearPendingAnswer(retry.workflowRunId)
          activeConversationId.value = event.conversation_id
          const key = conversationStorageKey()
          if (key) sessionStorage.setItem(key, event.conversation_id)
          messages.value[replyIndex] = { role: 'assistant', mode: event.intent === 'general' ? 'general' : event.intent === 'file_access' ? 'file_access' : event.intent === 'file_answer' ? 'file_answer' : event.intent === 'edit' ? 'artifact_edit' : event.intent === 'ppt_draft' ? 'ppt_draft' : retry.mode, answerStatus: event.answer.status,
            paragraphs: event.answer.paragraphs, citations: citationDocuments(event.answer.citations), edit: event.answer.edit, clarification: event.answer.clarification,
            documentRequested: event.answer.document_requested, createdArtifactId: event.answer.created_artifact_id,
            createdArtifactTitle: event.answer.created_artifact_title }
          if (event.answer.status === 'needs_clarification') openClarification(replyIndex)
          if (event.intent === 'edit' || event.intent === 'ppt_draft') void refreshWorkspace()
          publishConversationSync('upsert', event.conversation_id)
        }
      }, controller.signal, retry.workflowRunId, retry.target, retry.taskRequestId, retry.presentationBrief)
    if (answerAbort !== controller || sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
    void refreshConversations()
  } catch (error) {
    if (answerAbort !== controller || sessionState.value !== 'ready' || tokenAtStart !== savedToken()) return
    if (error instanceof AnswerStreamError &&
        ['MODEL_USE_APPROVAL_REQUIRED', 'SOURCE_UNAVAILABLE', 'SOURCE_NOT_ALLOWED'].includes(error.code))
      void refreshSelectedModelUseStatuses()
    const needsConfiguration = error instanceof AnswerStreamError &&
      (error.code === 'MODEL_AUTH_FAILED' || error.code === 'GENERAL_CHAT_NOT_CONFIGURED')
    const mode = error instanceof AnswerStreamError && error.code === 'GENERAL_CHAT_NOT_CONFIGURED'
      ? 'general' : messages.value[replyIndex]?.mode ?? retry.mode
    messages.value[replyIndex] = { role: 'assistant', mode, error: true, retry: needsConfiguration ? undefined : { ...retry },
      paragraphs: [error instanceof Error ? error.message : '问答失败'], citations: [] }
  }
  finally {
    if (answerAbort !== controller) return
    answerAbort = null
    questionBusy.value = false
    if (pendingConversationSync === activeConversationId.value && pendingConversationSync) {
      const id = pendingConversationSync
      pendingConversationSync = null
      void syncActiveConversation(id)
    }
  }
}
function newChat() { if (questionBusy.value) return; closeClarification(); conversationSyncSequence++; pendingConversationSync = null; clearPendingAnswer(); conversationLoadSequence++; conversationLoading.value = false; activeConversationId.value = null; messages.value = []; question.value = ''; editingArtifactId.value = null; editingSourceId.value = null; selectedSourceIds.value = []; focusEntry.value = true; const key = conversationStorageKey(); if (key) sessionStorage.setItem(key, 'new') }
function askAbout(doc: LibraryDocument) {
  if (collaborationAvailable.value && doc.visibility === '机密' &&
      (!modelUseStatus.value || (modelUseStatus.value.approval_required && !modelUseStatus.value.approved))) return
  selectedDoc.value = null
  navigate('assistant')
  editingArtifactId.value = null
  editingSourceId.value = String(doc.id)
  selectedSourceIds.value = [String(doc.id)]
  void ask(`请概括《${doc.title}》`)
}
function onQuestionKeydown(event: KeyboardEvent) {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask() }
}

const docModes = [
  { id: '摘要', icon: FileText, label: '资料摘要', subtitle: '按来源整理摘录' },
  { id: '对比', icon: SlidersHorizontal, label: '多资料对比', subtitle: '分来源核对差异' },
  { id: '流程', icon: LayoutList, label: '流程说明', subtitle: '梳理步骤与职责' },
  { id: '报告', icon: Files, label: '报告草稿', subtitle: '按结构组织信息' }
] as const
const docMode = ref<(typeof docModes)[number]['id']>('摘要')
const docSources = ref<(string | number)[]>([])
const docSourceSearch = ref('')
const docSourcePage = ref(1)
const preparedQuestion = ref<string | null>(null)
const draftTitle = ref('差旅报销流程说明')
const draftGoal = ref('梳理申请、审批、财务审核及到账时间，面向新员工阅读。')
const comparisonTopics = ref('适用范围\n审批流程\n时间与条件')
type ReviewEdit = { heading: string; decision: ComparisonReview['decision'] | ''; note: string }
const reviewEdits = ref<ReviewEdit[]>([])
const docNoteEdits = ref<string[]>([])
const slideNoteEdits = ref<string[]>([])
const draftReady = ref(false)
const outline = ref<string[]>([])
const draftEvidenceCurrent = computed(() => draftArtifact.value?.section_drafts.length === outline.value.length &&
  draftArtifact.value.section_drafts.every((section, index) => section.heading === outline.value[index]))
const docNotesDirty = computed(() => !!draftArtifact.value && draftEvidenceCurrent.value &&
  draftArtifact.value.section_drafts.some((section, index) => (docNoteEdits.value[index] ?? '').trim() !== (section.manual_note ?? '')))
const comparisonReviewSaved = computed(() => draftArtifact.value?.mode === 'comparison' && draftEvidenceCurrent.value &&
  draftArtifact.value.section_drafts.every((section, index) => !!section.review &&
    section.heading === reviewEdits.value[index]?.heading &&
    section.review.decision === reviewEdits.value[index]?.decision &&
    section.review.note === reviewEdits.value[index]?.note.trim()))
const draftInputsChanged = computed(() => !!draftArtifact.value && (
  draftArtifact.value.title !== draftTitle.value || draftArtifact.value.goal !== draftGoal.value ||
  draftArtifact.value.mode !== (docMode.value === '对比' ? 'comparison' : 'standard') ||
  (draftArtifact.value.mode === 'comparison' && draftArtifact.value.outline.join('\n') !== comparisonTopics.value.trim()) ||
  [...draftArtifact.value.source_ids].sort().join('|') !== docSources.value.map(String).sort().join('|')))
const sourcePageSize = 6
function sourceMatches(doc: LibraryDocument, query: string): boolean {
  return `${doc.title} ${doc.area} ${doc.owner}`.toLowerCase().includes(query.trim().toLowerCase())
}
const docSourceChoices = computed(() => docs.value.filter(doc => sourceMatches(doc, docSourceSearch.value)))
const pagedDocSourceChoices = computed(() => docSourceChoices.value.slice(
  (docSourcePage.value - 1) * sourcePageSize, docSourcePage.value * sourcePageSize))
watch(docSourceSearch, () => { docSourcePage.value = 1 })
watch(docSourceChoices, items => {
  docSourcePage.value = Math.min(docSourcePage.value, Math.max(1, Math.ceil(items.length / sourcePageSize)))
})
const slideReady = ref(false)
const slideIndex = ref(0)
const slideOutline = ref<string[]>([])
const activeSlideTitle = computed(() => slideOutline.value[slideIndex.value] ?? '演示文稿')
const activeSlideDraft = computed(() => slideArtifact.value?.section_drafts[slideIndex.value])
const slideEvidenceCurrent = computed(() => slideArtifact.value?.section_drafts.length === slideOutline.value.length &&
  slideArtifact.value.section_drafts.every((section, index) => section.heading === slideOutline.value[index]))
const slideNotesDirty = computed(() => !!slideArtifact.value && slideEvidenceCurrent.value &&
  slideArtifact.value.section_drafts.some((section, index) => (slideNoteEdits.value[index] ?? '').trim() !== (section.manual_note ?? '')))
const slidePreviewTheme = computed(() => slideArtifact.value?.theme ?? 'brief')
const slideBrandName = computed(() => slideArtifact.value?.brand_name ??
  (currentUser.value?.org_id === 'demo-org' ? '星图科技' : currentUser.value?.org_id ?? '星图科技'))
const slidePreviewLayout = computed(() => slideIndex.value === 0 ? 'cover' :
  slideIndex.value === slideOutline.value.length - 1 ? 'closing' : slideIndex.value % 2 ? 'split' : 'focus')
const slidePreviewReverse = computed(() => slidePreviewLayout.value === 'split' && (slideIndex.value + 1) % 4 === 0)
const slidePreviewDark = computed(() => slidePreviewLayout.value === 'closing' ||
  (slidePreviewLayout.value === 'focus' && slidePreviewTheme.value !== 'strategy') ||
  (slidePreviewTheme.value === 'strategy' && !slidePreviewReverse.value &&
    ['cover', 'split'].includes(slidePreviewLayout.value)))
const activeSlideVisual = computed(() => slideArtifact.value?.slide_visuals?.find(visual => visual.page_index === slideIndex.value))
const activeSlideBullets = computed(() => (activeSlideDraft.value?.ai_text ?? '').split(/\r?\n/)
  .map(line => line.trim().replace(/^[•*\-]\s*/, '')).filter(Boolean))
const slideImageBlobUrl = ref('')
const slidePreviewImage = computed(() => {
  if (activeSlideVisual.value?.source !== 'local' && slideImageBlobUrl.value) return slideImageBlobUrl.value
  if (activeSlideVisual.value?.asset_name) return `/slide-assets/${activeSlideVisual.value.asset_name}`
  return slidePreviewLayout.value === 'cover' ? '/slide-assets/workspace.jpg' :
    slidePreviewLayout.value === 'closing' ? '/slide-assets/planning.jpg' :
    slideIndex.value % 4 === 1 ? '/slide-assets/team.jpg' : '/slide-assets/planning.jpg'
})
watch([slideArtifact, slideIndex], async (_value, _oldValue, onCleanup) => {
  const item = slideArtifact.value
  const visual = item?.slide_visuals?.find(entry => entry.page_index === slideIndex.value)
  const controller = new AbortController()
  let objectUrl = ''
  slideImageBlobUrl.value = ''
  onCleanup(() => {
    controller.abort()
    if (objectUrl) URL.revokeObjectURL(objectUrl)
  })
  if (!item || !visual || visual.source === 'local') return
  try {
    objectUrl = URL.createObjectURL(await getSlideVisualImage(item.id, slideIndex.value, controller.signal))
    if (!controller.signal.aborted) slideImageBlobUrl.value = objectUrl
  } catch { /* Use the local theme asset when the protected image is unavailable. */ }
}, { immediate: true })

function prepareDocumentFromAnswer(index: number) {
  if (!availableDocumentActions(index).manual) return
  const answer = messages.value[index]
  const sourceIds = [...new Set(answer?.citations?.map(citation => String(citation.id)) ?? [])].slice(0, 10)
  const prompt = messages.value[index - 1]?.text?.trim()
  if (!prompt || !sourceIds.length || sessionState.value !== 'ready') return
  docMode.value = '摘要'
  docSources.value = sourceIds
  draftTitle.value = `${prompt.slice(0, 80)} · 资料整理`
  draftGoal.value = prompt.slice(0, 1000)
  preparedQuestion.value = prompt.slice(0, 100)
  draftArtifact.value = null
  draftReady.value = false
  outline.value = []
  docNoteEdits.value = []
  navigate('doc_editor')
}

function availableDocumentActions(index: number) {
  const answer = messages.value[index]
  if (answer?.mode === 'ppt_draft') return { manual: false, generate: false }
  return documentActions(messages.value[index - 1]?.text, {
    status: answer?.answerStatus,
    paragraphs: answer?.paragraphs,
    citationCount: answer?.citations?.length ?? 0,
    documentRequested: answer?.documentRequested
  })
}

async function openGeneratedSlides(id: string) {
  try {
    const item = await getArtifact(id)
    if (item.kind !== 'pptx') throw new Error('此草稿不是演示文稿')
    resumeArtifact(item)
  } catch (error) {
    notify(error instanceof Error ? error.message : 'PPT 草稿已不可用')
  }
}

async function composeDocumentFromAnswer(index: number) {
  const prompt = messages.value[index - 1]?.text?.trim()
  if (!prompt || !availableDocumentActions(index).generate || !activeConversationId.value || workBusy.value || !collaborationAvailable.value) return
  const requestId = `answer-doc-${activeConversationId.value}-${Math.floor(index / 2)}`
  const conversationId = activeConversationId.value
  messages.value[index] = { ...messages.value[index], draftError: undefined }
  composingAnswerKey.value = requestId
  workBusy.value = true
  try {
    const result = await composeAndRunFromQuestion(prompt, requestId, {
      conversation_id: conversationId, turn_index: Math.floor(index / 2)
    })
    resumeArtifact(result.artifact, false)
    if (result.run) collaborationRuns.value[result.artifact.id] = result.run
    await refreshWorkspace()
    notify(result.status === 'completed' ? 'AI 协作草稿已生成，请核对来源和建议文字'
      : result.status === 'failed' ? '草稿已保存；请在预览中查看失败节点并继续生成'
        : '已打开此问题的文档草稿，请核对来源')
  } catch (error) {
    const reason = error instanceof Error ? error.message : '创建文档草稿失败'
    if (activeConversationId.value === conversationId && messages.value[index - 1]?.text?.trim() === prompt)
      messages.value[index] = { ...messages.value[index], draftError: reason }
    notify(reason)
  }
  finally { workBusy.value = false; composingAnswerKey.value = null }
}

function addTask(title: string, type: string, sources: number) {
  tasks.value.unshift({ id: Date.now(), title, type, sources, updated: '刚刚', status: '待核对' })
}
function syncReviewEdits(item: Artifact) {
  reviewEdits.value = item.mode === 'comparison'
    ? item.section_drafts.map(section => ({ heading: section.heading, decision: section.review?.decision ?? '', note: section.review?.note ?? '' }))
    : []
}
function syncNoteEdits(item: Artifact) {
  const notes = item.section_drafts.map(section => section.manual_note ?? '')
  if (item.kind === 'docx') docNoteEdits.value = notes
  else slideNoteEdits.value = notes
}
async function saveNotes(item: Artifact | null) {
  if (!item || item.status !== 'pending') return
  const notes = item.kind === 'docx' ? docNoteEdits.value : slideNoteEdits.value
  const headings = item.kind === 'docx' ? outline.value : slideOutline.value
  if (item.section_drafts.some((section, index) => section.heading !== headings[index]))
    return notify('请先更新章节证据')
  workBusy.value = true
  try {
    const saved = await saveArtifactNotes(item.id, item.draft_token,
      item.section_drafts.map((section, index) => ({ heading: section.heading, text: notes[index] ?? '' })))
    if (item.kind === 'docx') draftArtifact.value = saved
    else slideArtifact.value = saved
    if (saved.draft_token !== item.draft_token) delete collaborationRuns.value[item.id]
    syncNoteEdits(saved)
    notify('人工补充已保存')
  } catch (error) { notify(error instanceof Error ? error.message : '保存失败') }
  finally { workBusy.value = false }
}
async function generateDraft() {
  const sourceNames = docs.value.filter(doc => docSources.value.includes(doc.id)).map(doc => doc.title)
  if (!draftTitle.value.trim() || sourceNames.length === 0) return notify('请填写标题并选择可见来源资料')
  if (docMode.value === '对比' && sourceNames.length < 2) return notify('多资料对比至少选择两份资料')
  const topics = comparisonTopics.value.split(/\r?\n/).map(topic => topic.trim()).filter(Boolean)
  if (docMode.value === '对比' && (topics.length < 1 || topics.length > 10 || topics.some(topic => topic.length > 100)))
    return notify('请填写 1 至 10 个对比主题，每行一个且不超过 100 字')
  const sourceHeadings = sourceNames.slice(0, 7)
  outline.value = preparedQuestion.value && docMode.value !== '对比'
    ? [preparedQuestion.value]
    : docMode.value === '对比'
    ? topics
    : docMode.value === '流程'
      ? ['办理步骤', '责任与时限', ...sourceHeadings, '待核对事项']
      : docMode.value === '报告'
        ? ['背景与目标', ...sourceHeadings, '建议与后续行动']
        : [...sourceHeadings, '待核对事项']
  preparedQuestion.value = null
  draftReady.value = true
  if (sessionState.value === 'demo') { addTask(draftTitle.value, `${docMode.value}草稿`, sourceNames.length); return }
  draftArtifact.value = null
  workBusy.value = true
  try {
    draftArtifact.value = await createArtifact('docx', draftTitle.value, draftGoal.value, docSources.value.map(String), outline.value, 'brief', docMode.value === '对比' ? 'comparison' : 'standard')
    syncReviewEdits(draftArtifact.value)
    syncNoteEdits(draftArtifact.value)
    await refreshWorkspace()
    notify('提纲已保存，请核对后导出')
  } catch (error) { draftReady.value = false; notify(error instanceof Error ? error.message : '创建失败') }
  finally { workBusy.value = false }
}
async function refreshArtifactEvidence(item: Artifact | null, headings: string[]) {
  if (!item || item.status === 'completed') return
  workBusy.value = true
  try {
    const preview = await previewArtifact(item.id, headings)
    if (item.kind === 'docx') {
      draftArtifact.value = preview
      if (preview.mode === 'comparison') comparisonTopics.value = preview.outline.join('\n')
      syncReviewEdits(preview)
      syncNoteEdits(preview)
    }
    else { slideArtifact.value = preview; syncNoteEdits(preview) }
    notify('章节证据已更新，请核对摘录与缺口')
  } catch (error) { notify(error instanceof Error ? error.message : '证据更新失败') }
  finally { workBusy.value = false }
}
async function runArtifactCollaboration(item: Artifact | null, requestedId?: string) {
  if (!item || item.status !== 'pending' || item.mode !== 'standard') return
  if (collaborationRetryExhausted(item))
    return notify('本轮 AI 协作已达重试上限，请重新创建任务')
  if ((item.kind === 'docx' && (docNotesDirty.value || !draftEvidenceCurrent.value || draftInputsChanged.value)) ||
      (item.kind === 'pptx' && (slideNotesDirty.value || !slideEvidenceCurrent.value)))
    return notify('请先保存当前改动并更新证据')
  workBusy.value = true
  activeCollaborationId.value = item.id
  try {
    const previous = collaborationRuns.value[item.id]
    const requestId = requestedId ?? (previous?.status === 'failed' && previous.can_retry && previous.draft_token === item.draft_token
      ? previous.request_id : crypto.randomUUID())
    const updated = await collaborateArtifact(item.id, item.draft_token, requestId)
    if (updated.kind === 'docx') draftArtifact.value = updated
    else {
      slideArtifact.value = updated
      try { slideArtifact.value = await generateSlideVisuals(updated.id, updated.draft_token) }
      catch { notify('AI 初稿已更新，配图暂不可用；可以稍后重新匹配') }
    }
    await refreshCollaborationRun(updated)
    notify(updated.kind === 'pptx'
      ? 'PPT 初稿已更新，请核对逐页内容与来源'
      : updated.reflection_trace.length ? 'AI 协作与反思已完成，请核对原文、引句和修订建议'
        : 'AI 协作草稿已生成，请核对原文、引句和建议文字')
  } catch (error) {
    await refreshCollaborationRun(item)
    notify(error instanceof Error ? error.message : 'AI 协作整理失败')
  }
  finally { activeCollaborationId.value = null; workBusy.value = false }
}
async function refreshSlideVisuals(item: Artifact | null) {
  if (!item || item.status !== 'pending' || !slideEvidenceCurrent.value || slideNotesDirty.value) return
  workBusy.value = true
  try {
    const updated = await generateSlideVisuals(item.id, item.draft_token)
    slideArtifact.value = updated
    const onlineCount = updated.slide_visuals.filter(visual => visual.source === 'online').length
    notify(onlineCount ? `已为 ${onlineCount} 页匹配在线图片，请核对是否适合内容` :
      onlineSlideImagesAvailable.value ? '在线图库暂不可用，已按页主题选用本地配图' :
        '已按页主题选用本地配图；配置 Unsplash Access Key 后可检索在线图片')
  } catch (error) { notify(error instanceof Error ? error.message : '配图匹配失败') }
  finally { workBusy.value = false }
}
async function runArtifactReflection(item: Artifact | null) {
  if (!item || item.status !== 'pending' || item.mode !== 'standard' || !reflectionAvailable.value) return
  if (!item.section_drafts.some(section => section.ai_text)) return notify('请先运行 AI 协作整理')
  if ((item.kind === 'docx' && (docNotesDirty.value || !draftEvidenceCurrent.value || draftInputsChanged.value)) ||
      (item.kind === 'pptx' && (slideNotesDirty.value || !slideEvidenceCurrent.value)))
    return notify('请先保存当前改动并更新证据')
  workBusy.value = true
  try {
    const updated = await reflectArtifact(item.id, item.draft_token, crypto.randomUUID())
    if (updated.kind === 'docx') { draftArtifact.value = updated; syncNoteEdits(updated) }
    else {
      slideArtifact.value = updated
      syncNoteEdits(updated)
      try { slideArtifact.value = await generateSlideVisuals(updated.id, updated.draft_token) }
      catch { /* Reflection text is saved even if photo matching fails. */ }
    }
    notify(updated.reflection_trace.at(-1)?.status === 'needs_review' ? '反思已完成，仍需人工核对' : 'AI 反思已完成，请核对修订内容')
  } catch (error) { notify(error instanceof Error ? error.message : 'AI 反思失败') }
  finally { workBusy.value = false }
}
async function saveComparisonReview() {
  const item = draftArtifact.value
  if (!item || item.mode !== 'comparison' || !draftEvidenceCurrent.value) return notify('请先更新并核对章节证据')
  if (reviewEdits.value.some((edit, index) => !edit.decision ||
      (item.section_drafts[index].evidence_gap && edit.decision !== 'unresolved') ||
      (edit.decision === 'different' && !edit.note.trim())))
    return notify('请为每个主题选择结论；发现差异时填写备注')
  workBusy.value = true
  try {
    draftArtifact.value = await reviewArtifact(item.id, reviewEdits.value as ComparisonReview[])
    syncReviewEdits(draftArtifact.value)
    notify('人工核对意见已保存')
  } catch (error) { notify(error instanceof Error ? error.message : '核对意见保存失败') }
  finally { workBusy.value = false }
}
async function exportArtifact(item: Artifact | null, headings: string[]) {
  if (sessionState.value === 'demo') return notify('界面演示不生成文件，请登录测试账号')
  if (!item) return notify('请先创建草稿')
  if (item.status === 'pending' && !item.section_drafts.every((section, index) => section.heading === headings[index]) )
    return notify('章节已修改，请先更新证据并核对')
  if (item.mode === 'comparison' && item.status === 'pending' && !comparisonReviewSaved.value)
    return notify('请先保存每个主题的人工核对结论')
  if (item.status === 'pending' && (item.kind === 'docx' ? docNotesDirty.value : slideNotesDirty.value))
    return notify('请先保存人工补充内容')
  workBusy.value = true
  try {
    if (item.kind === 'pptx' && item.status === 'pending' && !item.slide_visuals.length) {
      item = await generateSlideVisuals(item.id, item.draft_token)
      slideArtifact.value = item
    }
    const completed = await confirmArtifact(item.id, headings, item.draft_token)
    if (item.kind === 'docx') draftArtifact.value = completed
    else slideArtifact.value = completed
    await downloadArtifact(item.id, item.kind)
    await refreshWorkspace()
    notify('文件已生成并下载')
  } catch (error) { notify(error instanceof Error ? error.message : '导出失败') }
  finally { workBusy.value = false }
}
function toggleSource(list: (string | number)[], id: string | number) {
  const index = list.indexOf(id)
  if (index < 0) list.push(id)
  else list.splice(index, 1)
}
function handleFile(event: Event) {
  const input = event.target as HTMLInputElement
  selectedFile.value = input.files?.[0] ?? null
  if (selectedFile.value) uploadName.value = selectedFile.value.name.replace(/\.[^.]+$/, '')
}
async function submitUpload() {
  if (workBusy.value) return
  if (!selectedFile.value || !uploadName.value.trim()) return notify('请选择文件并填写资料名称')
  const ext = selectedFile.value.name.split('.').pop()?.toUpperCase()
  if (sessionState.value === 'ready') {
    workBusy.value = true
    try {
      await uploadDocument(selectedFile.value, uploadName.value.trim(), uploadArea.value, uploadVisibility.value)
      uploadOpen.value = false
      selectedFile.value = null
      await refreshWorkspace()
      notify('资料已上传，等待审核发布')
    } catch (error) { notify(error instanceof Error ? error.message : '上传失败') }
    finally { workBusy.value = false }
    return
  }
  if (ext !== 'PDF' && ext !== 'DOCX' && ext !== 'PPTX') return notify('演示列表仅支持 PDF、DOCX、PPTX')
  docs.value.unshift({ id: Date.now(), title: uploadName.value.trim(), type: ext, area: uploadArea.value, visibility: uploadVisibility.value, version: 'v1.0', date: '刚刚', owner: '林晓宇', excerpt: '演示资料尚未经过服务端解析与审核。', page: '待解析' })
  uploadOpen.value = false
  selectedFile.value = null
  uploadName.value = ''
  notify('已加入本地演示列表；正式上传需接入后端')
}
const taskFilter = ref<'全部' | WorkTask['status']>('全部')
const visibleTasks = computed(() => taskFilter.value === '全部' ? tasks.value : tasks.value.filter(task => task.status === taskFilter.value))
const taskPage = ref(1)
const taskPageSize = 10
const pagedTasks = computed(() => visibleTasks.value.slice(
  (taskPage.value - 1) * taskPageSize, taskPage.value * taskPageSize))
watch(taskFilter, () => { taskPage.value = 1 })
watch(visibleTasks, items => {
  taskPage.value = Math.min(taskPage.value, Math.max(1, Math.ceil(items.length / taskPageSize)))
})
</script>

<template>
  <LoginScreen v-if="sessionState === 'login' || sessionState === 'loading'"
    v-model:username="username" v-model:password="password" v-model:show-password="showPassword"
    :loading="sessionState === 'loading'" :busy="loginBusy" :error="loginError"
    @submit="submitLogin" @demo="enterDemo" />
  <div v-else class="app-frame" :class="{ 'assistant-view': currentView === 'assistant', 'focus-entry': currentView === 'assistant' && focusEntry, 'resizing-sidebar': sidebarResizing }" :style="{ '--sidebar-width': `${sidebarWidth}px` }">
    <div v-if="mobileNavOpen" class="mobile-scrim" @click="mobileNavOpen = false"></div>
    <aside class="sidebar" :class="{ open: mobileNavOpen }">
      <div class="brand"><div class="brand-icon">知</div><div><strong>知序</strong><span>企业知识工作台</span></div><button class="icon-btn close-nav" aria-label="关闭导航" title="关闭导航" @click="mobileNavOpen = false"><X :size="18" /></button></div>
      <button class="sidebar-new-chat" type="button" :disabled="questionBusy" @click="navigate('assistant'); newChat()"><Plus :size="17" />新建会话</button>
      <nav class="sidebar-primary" aria-label="主导航">
        <div class="nav-label">工作空间</div>
        <button v-for="item in navMain" :key="item.id" class="nav-link" :class="{ active: currentView === item.id }" @click="selectMainNav(item.id)"><component :is="item.icon" :size="18" /><span>{{ item.label }}</span></button>
      </nav>
      <section class="nav-chat-history" aria-label="最近会话">
        <div class="nav-subheading">最近会话</div>
        <div v-if="sessionState === 'ready'" class="conversation-history">
          <div v-for="conversation in conversations" :key="conversation.id" class="history-row" :class="{ active: activeConversationId === conversation.id && currentView === 'assistant' }">
            <button class="history-item" :disabled="questionBusy || conversationDeleteBusy" :title="conversation.title" @click="openConversation(conversation.id)"><span>{{ conversation.title }}</span></button>
            <button class="history-delete" type="button" :disabled="questionBusy || conversationDeleteBusy || conversationLoading" :aria-label="`删除会话：${conversation.title}`" :title="`删除会话：${conversation.title}`" @click="conversationToDelete = conversation"><Trash2 :size="14" /></button>
          </div>
          <span v-if="conversations.length === 0" class="history-empty">暂无会话</span>
        </div>
        <span v-else class="history-empty">演示会话</span>
      </section>
      <nav class="sidebar-management" aria-label="管理">
        <div class="nav-label">管理</div>
        <button v-for="item in navManage" :key="item.id" class="nav-link" :class="{ active: currentView === item.id }" @click="navigate(item.id)"><component :is="item.icon" :size="18" /><span>{{ item.label }}</span><span v-if="item.id === 'tasks'" class="nav-counter">{{ tasks.length }}</span></button>
      </nav>
      <div class="sidebar-foot"><div v-if="sessionState === 'demo'" class="demo-note"><LockKeyhole :size="14" />界面演示数据</div><div class="profile"><div class="profile-avatar">{{ currentUser?.user_id.slice(0, 1).toUpperCase() ?? '演' }}</div><div><strong>{{ currentUser?.user_id ?? '界面演示' }}</strong><span>{{ currentUser ? roleNames[currentUser.role] : '未连接企业资料' }}</span></div><button class="icon-btn" :aria-label="currentUser ? '退出登录' : '返回登录'" :title="currentUser ? '退出登录' : '返回登录'" @click="signOut"><LogOut :size="17" /></button></div></div>
      <div class="sidebar-resize-handle" role="separator" aria-label="调整导航宽度" aria-orientation="vertical" :aria-valuenow="sidebarWidth" aria-valuemin="190" aria-valuemax="420" tabindex="0" title="拖动调整导航宽度" @pointerdown="startSidebarResize" @keydown="resizeSidebarByKey"></div>
    </aside>

    <div class="main-frame">
      <header v-if="currentView !== 'assistant'" class="topbar"><div class="crumb"><button class="icon-btn mobile-menu" aria-label="打开导航" title="打开导航" @click="mobileNavOpen = true"><Menu :size="20" /></button><strong class="topbar-company">{{ enterpriseName }}</strong><ChevronRight :size="14" /><strong>{{ labels[currentView] }}</strong></div><div class="top-actions"><span v-if="sessionState === 'demo'" class="environment-pill">界面演示</span><button class="icon-btn" aria-label="通知" title="通知" @click="notify('暂无新通知')"><Bell :size="18" /></button><div class="header-avatar">{{ currentUser?.user_id.slice(0, 1).toUpperCase() ?? '演' }}</div></div></header>

      <main>
        <div v-if="currentView === 'library' && sessionState === 'ready'" class="catalog-status" role="status">
          <span v-if="documentsBusy">正在加载授权资料...</span>
          <span v-else-if="documentsError">{{ documentsError }}</span>
          <span v-else>当前账号可见 {{ docs.length }} 份本地合成资料</span>
          <button type="button" :disabled="documentsBusy" @click="refreshDocuments">刷新</button>
        </div>
        <div v-if="currentView === 'library' && sessionState === 'ready' && (pendingDocuments.length || pendingVersions.length)" class="pending-strip">
          <strong>待审核资料</strong>
          <div v-for="item in pendingDocuments" :key="item.id"><span>{{ item.title }} · {{ item.visibility }}</span><button type="button" @click="approveDocument(item.id)">发布</button></div>
          <div v-for="item in pendingVersions" :key="`${item.document_id}:${item.version}`"><span>{{ item.title }} · {{ item.version }} 新版本</span><button type="button" @click="approveVersion(item.document_id)">发布新版本</button></div>
        </div>
        <div v-if="currentView === 'tasks' && sessionState === 'ready' && artifacts.length" class="artifact-strip">
          <strong>已保存的生成任务 <small>{{ artifacts.length }} 项</small></strong>
          <div class="artifact-tools"><label class="artifact-search"><Search :size="15" /><input v-model="artifactSearch" type="search" placeholder="搜索任务名称或目标" aria-label="搜索已保存的生成任务" /></label><div class="artifact-status-filters" role="group" aria-label="筛选生成任务状态"><button v-for="status in artifactStatusOptions" :key="status" type="button" :class="{ active: artifactStatusFilter === status }" :aria-pressed="artifactStatusFilter === status" @click="artifactStatusFilter = status">{{ status }}</button></div></div>
          <div v-for="item in pagedArtifacts" :key="item.id" class="artifact-row"><span :title="item.title">{{ item.title }} · {{ item.kind.toUpperCase() }} · {{ item.source_status === 'stale' ? '来源已更新' : item.source_status === 'unverified' ? '来源版本未记录' : item.status === 'completed' ? '已完成' : '待确认' }}</span><button type="button" :disabled="item.source_status === 'stale'" @click="resumeArtifact(item)">{{ item.status === 'completed' ? '查看' : '继续编辑' }}</button></div>
          <p v-if="!filteredArtifacts.length" class="artifact-empty">没有匹配的生成任务</p>
          <ListPager :page="artifactPage" :total="filteredArtifacts.length" :page-size="artifactPageSize" @change="artifactPage = $event" />
        </div>
        <section v-if="currentView === 'assistant'" class="page chat-page">
          <div class="chat-shell"><div class="conversation">
              <div class="conversation-top">
                <div class="conversation-heading">
                  <button class="icon-btn mobile-menu" aria-label="打开导航" title="打开导航" @click="mobileNavOpen = true"><Menu :size="20" /></button>
                  <div class="conversation-workspace" :aria-label="`当前企业空间：${enterpriseName}，智能问答`"><span>{{ enterpriseName }}</span><ChevronRight :size="14" /><strong>智能问答</strong></div>
                </div>
                <div class="conversation-controls">
                  <span v-if="sessionState === 'demo'" class="environment-pill">界面演示</span>
                  <button class="button button-quiet focus-toggle" type="button" :aria-pressed="focusEntry" @click="focusEntry = !focusEntry"><Maximize2 v-if="focusEntry" :size="16" /><Minimize2 v-else :size="16" />{{ focusEntry ? '展开工作台' : '聚焦对话' }}</button>
                  <button class="icon-btn" aria-label="通知" title="通知" @click="notify('暂无新通知')"><Bell :size="18" /></button>
                  <div class="header-avatar">{{ currentUser?.user_id.slice(0, 1).toUpperCase() ?? '演' }}</div>
                </div>
              </div>
              <div v-if="focusEntry" class="focus-hero"><div class="focus-hero-mark" aria-hidden="true"><Sparkles :size="22" /></div><span class="focus-greeting">你好，{{ currentUser?.user_id || '访客' }}</span><h1>今天，想探索些什么？</h1><p>从企业知识中发现答案，让每一次工作更高效。</p></div>
              <div ref="messageList" class="message-list" :inert="focusEntry ? true : undefined">
                <div v-if="messages.length === 0" class="empty-conversation"><div class="assistant-glyph"><Sparkles :size="23" /></div><h2>从一个问题开始</h2><p>可以直接提问，也可以选择文件后问答、修改或生成 PPT。</p><div class="quick-questions"><button @click="ask('出差报销需要哪些审批？')">出差报销流程 <ArrowRight :size="14" /></button><button @click="ask('工作满3年有多少年假？')">年假有多少天 <ArrowRight :size="14" /></button></div></div>
                <template v-for="(message, index) in messages" :key="index">
                  <div v-if="message.role === 'user'" class="user-message">
                    <div v-if="message.target" class="user-file-chip" :title="targetLabel(message.target)">
                      <FileText :size="15" /><span>{{ targetLabel(message.target) }}</span><small>{{ targetType(message.target) }}</small>
                    </div>
                    <div class="user-bubble">{{ message.text }}</div>
                  </div>
                  <div v-else class="assistant-answer"><span class="answer-avatar">知</span><div>
                    <strong>{{ message.mode === 'ppt_draft' ? 'PPT 初稿' : message.mode === 'artifact_edit' ? '文件修改' : message.mode === 'file_access' ? '文件权限' : message.mode === 'file_answer' ? '所选文件问答' : message.mode === 'general' ? '普通对话' : message.answerStatus === 'needs_clarification' ? '补充条件' : message.answerStatus === 'answered' ? '制度条件问答' : message.mode === 'gpt' ? 'GPT 引句' : message.mode === 'demo' ? '演示资料回答' : '授权资料原文摘录' }}</strong>
                    <div v-if="(message.mode === 'general' || message.mode === 'file_access') && !message.error" class="answer-markdown" v-html="renderGeneralAnswer(message.paragraphs)"></div>
                    <template v-else><p v-for="(paragraph, p) in displayedParagraphs(message)" :key="p">{{ paragraph }}</p></template>
                    <div v-if="message.edit" class="edit-proposal"><div class="edit-proposal-title"><FileText :size="16" /><strong>{{ message.edit.artifact_title }}</strong><span>{{ message.edit.kind.toUpperCase() }} · {{ message.edit.heading }}</span></div><div class="edit-diff"><div><small>修改前</small><p>{{ message.edit.before_text }}</p></div><div><small>修改后</small><p>{{ message.edit.revised_text }}</p></div></div><p class="edit-evidence">依据原文：{{ message.edit.source_quote }}</p><div class="edit-proposal-actions"><span v-if="message.edit.status === 'applied'">已保存到草稿</span><span v-else-if="message.edit.status === 'stale'">来源已变化，需重新创建草稿</span><span v-else-if="message.edit.status === 'outdated'">草稿已变化，请重新提出修改</span><button v-else class="button button-primary" type="button" :disabled="questionBusy" @click="applyChatEdit(index, message.edit)"><Check :size="14" />确认修改</button><button type="button" class="button button-quiet" @click="artifacts.find(item => item.id === message.edit?.artifact_id) && resumeArtifact(artifacts.find(item => item.id === message.edit?.artifact_id)!)">查看草稿</button></div></div>
                    <div v-if="message.createdArtifactId" class="chat-slide-card"><div class="chat-slide-card-icon"><Presentation :size="21" /></div><div class="chat-slide-card-copy"><strong>{{ message.createdArtifactTitle || '演示文稿初稿' }}</strong><span>PPTX · 依据所选资料生成 · 待核对</span></div><button class="button button-quiet" type="button" @click="openGeneratedSlides(message.createdArtifactId)">查看与导出 <ArrowRight :size="15" /></button></div>
                    <button v-for="(citation, c) in message.citations" :key="c" class="inline-citation" @click="selectedDoc = citation">[{{ c + 1 }}] {{ citation.title }}</button>
                    <button v-if="sessionState === 'ready' && message.clarification && !message.streaming && !message.error" class="answer-retry clarification-trigger" type="button" :disabled="questionBusy" @click="openClarification(index)">补充{{ message.clarification.field }} <ArrowRight :size="14" /></button>
                    <button v-if="sessionState === 'ready' && !message.streaming && !message.error && availableDocumentActions(index).manual" class="answer-retry" type="button" @click="prepareDocumentFromAnswer(index)"><FilePlus2 :size="14" />手动整理文档</button><button v-if="sessionState === 'ready' && collaborationAvailable && activeConversationId && !message.streaming && !message.error && availableDocumentActions(index).generate" class="answer-retry" type="button" :disabled="workBusy" :title="composingAnswerKey === `answer-doc-${activeConversationId}-${Math.floor(index / 2)}` ? '正在依据当前授权引用生成待核对 DOCX 草稿' : '依据当前授权引用生成待核对 DOCX 草稿'" @click="composeDocumentFromAnswer(index)"><LoaderCircle v-if="composingAnswerKey === `answer-doc-${activeConversationId}-${Math.floor(index / 2)}`" class="answer-wait-icon" :size="14" aria-hidden="true" /><Sparkles v-else :size="14" />{{ composingAnswerKey === `answer-doc-${activeConversationId}-${Math.floor(index / 2)}` ? '正在生成草稿' : '生成文档草稿' }}</button>
                    <p v-if="message.draftError" class="answer-action-error" role="alert">草稿未生成：{{ message.draftError }}</p>
                    <div class="answer-disclaimer" :class="{ processing: message.streaming }" role="status"><LoaderCircle v-if="message.streaming" class="answer-wait-icon" :size="14" aria-hidden="true" /><ShieldCheck v-else :size="14" aria-hidden="true" />{{ message.streaming ? answerProgressText(message) : message.error ? '本次请求未完成' : message.mode === 'ppt_draft' ? '草稿仅依据所选资料，导出前请逐页核对' : message.mode === 'artifact_edit' ? 'AI 修改需人工确认，原资料不会被覆盖' : message.mode === 'file_access' ? '依据当前账号的文件权限，操作时会重新核验' : message.mode === 'general' ? '普通对话未使用企业资料' : message.answerStatus === 'needs_clarification' ? '补充条件后继续依据授权资料回答' : message.mode === 'file_answer' ? '仅依据所选文件，请核对内容' : message.citations?.length ? '请核对引用原文' : '未找到足够依据' }}</div>
                    <button v-if="message.error && message.retry" class="answer-retry" type="button" :disabled="questionBusy" @click="retryAnswer(index)">重试回答 <ArrowRight :size="14" /></button>
                  </div></div>
                </template>
              </div>
              <form class="composer" @submit.prevent="ask()">
                <textarea ref="questionInput" v-model="question" rows="2" :disabled="conversationLoading || questionBusy" placeholder="有什么可以帮你？" aria-label="输入问题或文件修改要求" @keydown="onQuestionKeydown"></textarea>
                <div v-if="editingArtifact || selectedSourceIds.length" class="composer-attachments" aria-label="已选文件">
                  <span v-if="editingArtifact" class="composer-attachment" :title="editingArtifact.title"><FileText :size="14" /><span>{{ editingArtifact.title }}</span><button type="button" :aria-label="`移除${editingArtifact.title}`" @click="clearEditTarget"><X :size="13" /></button></span>
                  <span v-for="id in selectedSourceIds" :key="id" class="composer-attachment" :title="docs.find(item => String(item.id) === id)?.title || '已选文件'"><FileText :size="14" /><span>{{ docs.find(item => String(item.id) === id)?.title || '已选文件' }}</span><button type="button" :aria-label="`移除${docs.find(item => String(item.id) === id)?.title || '已选文件'}`" @click="selectEditSource(id)"><X :size="13" /></button></span>
                </div>
                <div v-if="selectedApprovalDocument && collaborationAvailable" class="composer-approval-notice" role="status">
                  <LockKeyhole :size="14" aria-hidden="true" />
                  <span v-if="selectedApprovalStatus === undefined">正在核对所选机密资料的 AI 处理许可…</span>
                  <span v-else-if="selectedApprovalStatus === null">暂时无法核对《{{ selectedApprovalDocument.title }}》的 AI 处理许可。</span>
                  <span v-else>《{{ selectedApprovalDocument.title }}》尚未获准用于 AI 处理；涉及该文件的问答、编辑和 PPT 生成会被拦截。</span>
                  <button type="button" @click="selectedDoc = selectedApprovalDocument">查看资料</button>
                </div>
                <div class="composer-actions">
                  <details v-if="sessionState === 'ready'" ref="editMenu" class="scope-menu edit-menu" @toggle="onEditMenuToggle" @keydown.esc.stop.prevent="editMenu && (editMenu.open = false)">
                    <summary class="composer-tool-button" aria-label="添加文件" title="添加文件"><Plus :size="16" /><span>添加文件</span><ChevronDown :size="14" /></summary>
                    <div class="scope-menu-panel edit-menu-panel">
                      <div class="edit-menu-actions">
                        <button type="button" @click="openFilePicker"><BookOpenText :size="16" />从知识库选择<ChevronRight :size="15" /></button>
                        <button v-if="currentUser?.role === 'department_manager' || currentUser?.role === 'knowledge_admin'" type="button" @click="openUploadFromComposer"><Upload :size="16" />上传本地文件<ArrowUpRight :size="15" /></button>
                      </div>
                      <div v-if="filePickerOpen" class="edit-menu-browser">
                      <div class="edit-menu-selection-bar"><span>已选 {{ selectedSourceIds.length }} 份文件</span><button type="button" @click="editMenu && (editMenu.open = false)">完成选择</button></div>
                      <div class="edit-menu-search"><Search :size="16" /><input ref="fileSearchInput" v-model="fileSearch" type="search" placeholder="搜索文件名、类型或部门" aria-label="搜索文件" @keydown.enter.prevent /></div>
                      <div class="edit-menu-results">
                        <button v-if="editingArtifactId || selectedSourceIds.length" class="edit-menu-clear" type="button" @click="clearEditTarget">取消选择</button>
                        <div v-if="filteredEditableArtifacts.length" class="scope-menu-heading">我的草稿 <small>{{ filteredEditableArtifacts.length }} 份</small></div>
                        <div v-for="item in filteredEditableArtifacts" :key="item.id" class="edit-menu-row" :class="{ selected: editingArtifactId === item.id }">
                          <button class="edit-menu-select" type="button" :aria-pressed="editingArtifactId === item.id" @click="selectEditArtifact(item.id)"><span>{{ item.title }}</span><small>{{ item.kind.toUpperCase() }} · {{ item.source_ids.length }} 份来源</small></button>
                          <button class="edit-menu-preview" type="button" :aria-label="`预览 ${item.title}`" :title="`预览 ${item.title}`" @click="openEditPreview('artifact', item.id, item.title)"><Eye :size="16" /></button>
                        </div>
                        <div v-if="filteredSourceDocs.length" class="scope-menu-heading">可见资料 <small>{{ filteredSourceDocs.length }} 份</small></div>
                        <div v-for="item in filteredSourceDocs" :key="item.id" class="edit-menu-row" :class="{ selected: selectedSourceIds.includes(String(item.id)) }">
                          <button class="edit-menu-select" type="button" :aria-pressed="selectedSourceIds.includes(String(item.id))" @click="selectEditSource(String(item.id))"><span>{{ selectedSourceIds.includes(String(item.id)) ? '✓ ' : '' }}{{ item.title }}</span><small>{{ item.type }} · {{ item.area }}{{ item.visibility === '机密' ? ' · 机密' : '' }}</small></button>
                          <button class="edit-menu-preview" type="button" :aria-label="`预览 ${item.title}`" :title="`预览 ${item.title}`" @click="openEditPreview('source', String(item.id), item.title)"><Eye :size="16" /></button>
                        </div>
                        <p v-if="!filteredEditableArtifacts.length && !filteredSourceDocs.length" class="edit-menu-empty">没有匹配的文件</p>
                      </div>
                      </div>
                    </div>
                  </details>
                  <button v-if="sessionState === 'ready' && collaborationAvailable" class="composer-tool-button" type="button" :disabled="questionBusy || conversationLoading" @click="openPptDialog"><Presentation :size="16" /><span>生成 PPT</span></button>
                  <select v-if="sessionState === 'ready' && gptAvailable && !editingArtifact && !selectedSourceIds.length" v-model="answerMode" class="composer-mode" :disabled="questionBusy" aria-label="回答方式" title="回答方式"><option value="extract">原文摘录</option><option value="gpt">GPT 引句</option></select>
                  <button class="send-button" type="submit" :disabled="questionBusy || conversationLoading || !question.trim()" :aria-label="questionBusy ? '正在发送' : '发送问题'" :title="questionBusy ? '正在发送' : '发送问题'"><LoaderCircle v-if="questionBusy" class="answer-wait-icon" :size="18" /><ArrowUp v-else :size="18" /></button>
                </div>
              </form>
              <div v-if="focusEntry && sessionState === 'ready'" class="entry-actions" aria-label="快捷操作">
                <button type="button" @click="prepareQuickAction('summary')"><FileText :size="17" />文档总结</button>
                <button type="button" @click="prepareQuickAction('compare')"><Files :size="17" />文件对比</button>
                <button v-if="collaborationAvailable" type="button" @click="prepareQuickAction('ppt')"><Presentation :size="17" />PPT 生成</button>
                <button type="button" @click="prepareQuickAction('knowledge')"><BookOpenText :size="17" />知识库问答</button>
              </div>
            </div>
            </div>
        </section>

        <section v-else-if="currentView === 'library'" class="page standard-page library-page">
          <div class="stats-row"><div><span>可见资料</span><strong>{{ docs.length }}</strong></div><div><span>制度规范</span><strong>{{ docs.filter(d => d.area === '制度规范').length }}</strong></div><div><span>产品资料</span><strong>{{ docs.filter(d => d.area === '产品资料').length }}</strong></div><div><span>项目空间</span><strong>{{ docs.filter(d => d.area === '项目空间').length }}</strong></div></div>
          <div class="toolbar"><div class="search-field"><Search :size="17" /><input v-model="search" type="search" placeholder="搜索文件名或负责人" aria-label="搜索资料" /></div><details ref="categoryMenu" class="filter-menu" @keydown.esc.stop.prevent="categoryMenu && (categoryMenu.open = false)"><summary aria-label="资料分类" @click="visibilityMenu && (visibilityMenu.open = false)"><span>{{ category }}</span><ChevronDown :size="15" /></summary><div class="filter-menu-panel" role="group" aria-label="资料分类选项"><div class="filter-menu-title">资料分类</div><button v-for="item in categoryOptions" :key="item" type="button" :class="{ selected: category === item }" :aria-pressed="category === item" @click="selectCategory(item)"><span>{{ item }}</span><small>{{ item === '全部分类' ? docs.length : docs.filter(doc => doc.area === item).length }}</small><Check v-if="category === item" :size="15" /></button></div></details><details ref="visibilityMenu" class="filter-menu" @keydown.esc.stop.prevent="visibilityMenu && (visibilityMenu.open = false)"><summary aria-label="可见范围" @click="categoryMenu && (categoryMenu.open = false)"><span>{{ visibility }}</span><ChevronDown :size="15" /></summary><div class="filter-menu-panel" role="group" aria-label="可见范围选项"><div class="filter-menu-title">可见范围</div><button v-for="item in visibilityOptions" :key="item" type="button" :class="{ selected: visibility === item }" :aria-pressed="visibility === item" @click="selectVisibility(item)"><span>{{ item }}</span><small>{{ item === '全部权限' ? docs.length : docs.filter(doc => doc.visibility === item).length }}</small><Check v-if="visibility === item" :size="15" /></button></div></details><button v-if="sessionState === 'demo' || currentUser?.role === 'department_manager' || currentUser?.role === 'knowledge_admin'" class="button button-primary upload-button" @click="uploadOpen = true"><Upload :size="16" />上传资料</button></div>
          <div class="data-surface">
            <table>
              <thead><tr><th>资料名称</th><th>知识空间</th><th>可见范围</th><th>版本</th><th>原件</th><th>更新</th><th></th></tr></thead>
              <tbody>
                <tr v-for="doc in pagedDocs" :key="doc.id">
                  <td data-label="资料名称"><div class="file-cell"><span class="file-tile" :class="doc.type.toLowerCase()"><Presentation v-if="doc.type === 'PPTX'" :size="18" /><FileText v-else :size="18" /></span><span><strong>{{ doc.title }}</strong><small>{{ doc.type }} · {{ doc.owner }}</small></span></div></td>
                  <td data-label="知识空间">{{ doc.area }}</td>
                  <td data-label="可见范围"><span class="visibility-tag" :class="doc.visibility === '机密' ? 'secret' : doc.visibility === '部门受限' ? 'department' : ''">{{ doc.visibility }}</span></td>
                  <td data-label="版本">{{ doc.version }}</td>
                  <td data-label="原件"><span class="original-status" :class="{ available: doc.has_original }">{{ doc.has_original ? '可下载' : '无原件' }}</span></td>
                  <td data-label="更新">{{ doc.date }}</td>
                  <td><button class="link-button" :aria-label="`查看 ${doc.title}`" @click="selectedDoc = doc">查看 <ArrowRight :size="14" /></button></td>
                </tr>
              </tbody>
            </table>
            <div v-if="filteredDocs.length === 0" class="table-empty"><Search :size="26" /><strong>没有找到匹配资料</strong><span>试试调整搜索词或筛选条件</span></div>
            <ListPager :page="libraryPage" :total="filteredDocs.length" :page-size="libraryPageSize" @change="libraryPage = $event" />
          </div>
        </section>

        <DepartmentMeeting v-else-if="currentView === 'documents'" :user="sessionState === 'ready' ? currentUser : null" />
        <section v-else-if="currentView === 'doc_editor'" class="page standard-page">
          <div class="creation-grid"><div class="creation-form">
            <div class="step"><span class="step-num">02</span><div><h2>来源资料 <small>已选 {{ docSources.length }} 份</small></h2><label class="source-search"><Search :size="14" /><input v-model="docSourceSearch" type="search" placeholder="查找来源资料" aria-label="查找文档来源" /></label><div class="source-list"><label v-for="doc in pagedDocSourceChoices" :key="doc.id" class="source-row"><input type="checkbox" :checked="docSources.includes(doc.id)" @change="toggleSource(docSources, doc.id)" /><span><strong>{{ doc.title }}</strong><small>{{ doc.area }} · {{ doc.version }}</small></span><span class="visibility-tag compact" :class="doc.visibility === '机密' ? 'secret' : doc.visibility === '部门受限' ? 'department' : ''">{{ doc.visibility }}</span></label><p v-if="!docSourceChoices.length" class="source-empty">没有匹配的资料</p></div><ListPager :page="docSourcePage" :total="docSourceChoices.length" :page-size="sourcePageSize" @change="docSourcePage = $event" /></div></div>
            <div class="step"><span class="step-num">03</span><div><h2>任务要求</h2><label class="field-label">文档标题<input v-model="draftTitle" /></label><label class="field-label">整理重点<textarea v-model="draftGoal" rows="3"></textarea></label><label v-if="docMode === '对比'" class="field-label">对比主题（每行一个）<textarea v-model="comparisonTopics" rows="4" /></label><div class="form-end"><button class="button button-primary" :disabled="workBusy" @click="generateDraft"><Sparkles :size="16" />生成章节草稿</button></div></div></div>
            </div><div class="preview-panel"><div class="preview-header"><div><span>草稿预览</span><strong>{{ draftArtifact?.title || draftTitle || '未命名文档' }}</strong></div><button v-if="draftArtifact?.status === 'pending' && draftArtifact.mode === 'standard'" class="button button-quiet" :disabled="!collaborationAvailable || workBusy || !draftEvidenceCurrent || draftInputsChanged || docNotesDirty || collaborationRetryExhausted(draftArtifact)" title="将所选资料的授权摘录发送到已配置的模型服务" @click="runArtifactCollaboration(draftArtifact)"><Sparkles :size="15" />{{ collaborationRuns[draftArtifact.id]?.status === 'failed' && collaborationRuns[draftArtifact.id]?.draft_token === draftArtifact.draft_token ? collaborationRuns[draftArtifact.id]?.can_retry ? '继续 AI 协作' : '已达重试上限' : 'AI 协作整理' }}</button><button v-if="draftArtifact?.status === 'pending' && draftArtifact.mode === 'standard' && draftArtifact.section_drafts.some(section => section.ai_text) && !draftArtifact.reflection_trace.length" class="button button-quiet" :disabled="!reflectionAvailable || workBusy || !draftEvidenceCurrent || draftInputsChanged || docNotesDirty" title="让 Critic 检查 AI 建议并限次修订" @click="runArtifactReflection(draftArtifact)"><Brain :size="15" />AI 反思</button><span class="status-badge">{{ draftArtifact?.status === 'completed' ? '已完成' : draftReady ? '待人工核对' : '待生成' }}</span></div>
            <p v-if="draftArtifact?.status === 'pending' && draftArtifact.mode === 'standard' && !draftArtifact.collaboration_trace.length" class="ai-consent">运行后，所选资料的授权摘录会发送到已配置的模型服务。</p>
            <AgentCollaborationTimeline v-if="sessionState === 'ready' && docMode !== '对比'" :artifact="draftArtifact" :run="draftArtifact ? collaborationRuns[draftArtifact.id] : undefined" :running="activeCollaborationId === draftArtifact?.id" :available="collaborationAvailable" />
            <div v-if="draftEvidenceCurrent && draftArtifact?.section_drafts.some(section => section.ai_text)" class="ai-suggestions"><div v-for="section in draftArtifact.section_drafts.filter(section => section.ai_text)" :key="section.heading"><strong>{{ section.heading }} · AI 建议</strong><p>{{ section.ai_text }}</p><template v-if="section.ai_evidence?.length"><small v-for="entry in section.ai_evidence" :key="entry.citation.document_id">{{ entry.citation.title }} {{ entry.citation.version }} · {{ entry.citation.location }}：{{ entry.quote }}</small></template><small v-else>依据原文：{{ section.ai_quote }}</small></div></div>
            <div class="paper"><span class="paper-rule"></span><template v-if="draftReady"><h2>{{ draftArtifact?.title || draftTitle }}</h2><p class="paper-meta">{{ draftArtifact?.source_ids.length ?? docSources.length }} 份来源资料</p><p class="paper-note">{{ draftArtifact?.goal ?? draftGoal }}</p><p v-if="draftInputsChanged" class="evidence-gap">表单内容已改变；此预览和导出仍属于已保存任务。请重新生成章节草稿。</p>
              <div v-for="(heading, index) in outline" :key="index" class="draft-section"><label class="outline-edit"><span>{{ String(index + 1).padStart(2, '0') }}</span><input v-model="outline[index]" :disabled="draftArtifact?.status === 'completed'" :aria-label="`章节 ${index + 1}`" /></label>
                <template v-if="draftEvidenceCurrent && draftArtifact?.section_drafts[index]"><template v-if="draftArtifact.section_drafts[index].sources"><div v-for="source in draftArtifact.section_drafts[index].sources" :key="source.document_id" class="comparison-source"><strong>{{ source.title }} · {{ source.version }}</strong><p v-if="source.evidence_gap" class="evidence-gap">此来源未找到与本主题直接相关的片段。</p><template v-else><p class="draft-excerpt">{{ source.text }}</p><p class="draft-citation">{{ source.citation?.location }}</p></template></div><p class="comparison-review">{{ draftArtifact.section_drafts[index].comparison_status === 'missing_evidence' ? '部分来源缺少匹配证据，需补充并人工核对。' : '各来源摘录待人工核对差异与冲突。' }}</p><div v-if="draftArtifact.status === 'pending' && reviewEdits[index]" class="comparison-review-form"><label class="field-label">人工核对结论<select v-model="reviewEdits[index].decision" :aria-label="`主题 ${index + 1} 核对结论`"><option value="">请选择</option><option value="aligned" :disabled="draftArtifact.section_drafts[index].evidence_gap">无显著差异</option><option value="different" :disabled="draftArtifact.section_drafts[index].evidence_gap">发现差异</option><option value="unresolved">证据不足，待核对</option></select></label><label class="field-label">核对备注<textarea v-model="reviewEdits[index].note" :aria-label="`主题 ${index + 1} 核对备注`" rows="2" maxlength="500"></textarea></label></div><p v-else-if="draftArtifact.section_drafts[index].review" class="comparison-human-note">人工核对：{{ draftArtifact.section_drafts[index].review?.decision === 'aligned' ? '无显著差异' : draftArtifact.section_drafts[index].review?.decision === 'different' ? '发现差异' : '证据不足，待核对' }}<span v-if="draftArtifact.section_drafts[index].review?.note"> · {{ draftArtifact.section_drafts[index].review?.note }}</span></p></template><p v-else-if="draftArtifact.section_drafts[index].evidence_gap" class="evidence-gap">待补充证据：所选资料未找到与本章节直接相关的片段。</p><template v-else><p class="draft-excerpt">{{ draftArtifact.section_drafts[index].text }}</p><p class="draft-citation">来源：{{ draftArtifact.section_drafts[index].citation?.title }} {{ draftArtifact.section_drafts[index].citation?.version }} · {{ draftArtifact.section_drafts[index].citation?.location }}</p></template></template>
                <div v-if="draftEvidenceCurrent && draftArtifact?.section_drafts[index]?.supporting_sources?.length && draftArtifact.section_drafts[index].supporting_sources!.length > 1" class="comparison-source"><strong>补充来源</strong><div v-for="source in draftArtifact.section_drafts[index].supporting_sources!.slice(1)" :key="source.citation.document_id"><p class="draft-excerpt">{{ source.text }}</p><p class="draft-citation">{{ source.citation.title }} {{ source.citation.version }} · {{ source.citation.location }}</p></div></div>
                <label v-if="draftEvidenceCurrent && draftArtifact?.status === 'pending'" class="field-label manual-note-field">人工补充<textarea v-model="docNoteEdits[index]" :aria-label="`章节 ${index + 1} 人工补充`" maxlength="1200" rows="3" placeholder="补充自己的核对意见或说明"></textarea></label>
                <p v-else-if="draftEvidenceCurrent && draftArtifact?.section_drafts[index]?.manual_note" class="manual-note-readonly">人工补充（{{ draftArtifact.section_drafts[index].manual_note_by }}）：{{ draftArtifact.section_drafts[index].manual_note }}</p>
              </div><p v-if="draftArtifact?.status === 'completed' && !draftArtifact.section_drafts.length" class="evidence-gap">旧文件未保存章节证据，可下载原文件核对。</p><p v-else-if="!draftEvidenceCurrent && sessionState !== 'demo'" class="evidence-gap">章节已修改，需更新证据后核对。</p>
            </template><div v-else class="paper-placeholder"><FileText :size="30" /><strong>章节草稿将在这里显示</strong><span>选择资料并填写整理要求后开始</span></div></div>
            <div class="preview-footer"><span>{{ draftReady ? '请核对摘录和来源' : '来源资料由服务端检查' }}</span><button v-if="draftReady && !draftEvidenceCurrent && draftArtifact?.status === 'pending'" class="button button-quiet" :disabled="workBusy" @click="refreshArtifactEvidence(draftArtifact, outline)">更新证据</button><button v-if="draftArtifact?.mode === 'comparison' && draftArtifact.status === 'pending' && draftEvidenceCurrent" class="button button-quiet" :disabled="workBusy || comparisonReviewSaved" @click="saveComparisonReview"><FileCheck2 :size="16" />{{ comparisonReviewSaved ? '已保存核对' : '保存核对意见' }}</button><button v-if="draftArtifact?.status === 'pending' && draftEvidenceCurrent" class="button button-quiet" :disabled="workBusy || !docNotesDirty" @click="saveNotes(draftArtifact)">{{ docNotesDirty ? '保存人工补充' : '补充已保存' }}</button><button class="button button-quiet" :disabled="!draftReady || workBusy || (sessionState !== 'demo' && !draftEvidenceCurrent && draftArtifact?.status !== 'completed')" @click="exportArtifact(draftArtifact, outline)"><ArrowDownToLine :size="16" />导出 DOCX</button></div>
          </div></div>
        </section>

        <section v-else-if="currentView === 'slides'" class="page standard-page">
          <div class="slide-editor-heading"><button class="button button-quiet" type="button" @click="navigate('assistant')"><ChevronLeft :size="16" />返回对话</button><div><strong>{{ slideArtifact?.title }}</strong><span>{{ slideOutline.length }} 页 · {{ slideArtifact?.source_ids.length }} 份来源资料 · {{ slideArtifact?.theme === 'strategy' ? '战略汇报' : '清晰简报' }}</span></div></div>
          <div class="preview-panel slide-preview"><div class="preview-header"><div><span>草稿预览</span><strong>第 {{ slideIndex + 1 }} 页 / 共 {{ slideOutline.length }} 页</strong></div><button v-if="slideArtifact?.status === 'pending'" class="button button-quiet" :disabled="!collaborationAvailable || workBusy || !slideEvidenceCurrent || slideNotesDirty || collaborationRetryExhausted(slideArtifact)" title="根据所选资料生成或重新生成逐页 AI 初稿" @click="runArtifactCollaboration(slideArtifact)"><Sparkles :size="15" />{{ activeCollaborationId === slideArtifact.id ? '正在生成初稿' : collaborationRuns[slideArtifact.id]?.status === 'failed' && collaborationRuns[slideArtifact.id]?.draft_token === slideArtifact.draft_token ? collaborationRuns[slideArtifact.id]?.can_retry ? '继续生成初稿' : '已达重试上限' : slideArtifact.section_drafts.some(section => section.ai_text) ? '重新生成初稿' : '生成 AI 初稿' }}</button><button v-if="slideArtifact?.status === 'pending'" class="button button-quiet" :disabled="workBusy || !slideEvidenceCurrent || slideNotesDirty" title="按逐页内容匹配图片；在线图库未配置时使用本地素材" @click="refreshSlideVisuals(slideArtifact)"><ImagePlus :size="15" />匹配配图</button><button v-if="slideArtifact?.status === 'pending' && slideArtifact.mode === 'standard' && slideArtifact.section_drafts.some(section => section.ai_text) && !slideArtifact.reflection_trace.length" class="button button-quiet" :disabled="!reflectionAvailable || workBusy || !slideEvidenceCurrent || slideNotesDirty" title="让 Critic 检查 AI 初稿并限次修订" @click="runArtifactReflection(slideArtifact)"><Brain :size="15" />AI 反思</button><span class="status-badge">{{ slideArtifact?.status === 'completed' ? '已完成' : slideArtifact?.section_drafts.some(section => section.ai_text) ? 'AI 初稿待核对' : slideReady ? '待人工核对' : '待生成' }}</span></div>
            <p v-if="slideArtifact?.status === 'pending' && !slideArtifact.collaboration_trace.length" class="ai-consent">运行后，所选资料的授权摘录会发送到已配置的模型服务。</p>
            <AgentCollaborationTimeline v-if="sessionState === 'ready'" :artifact="slideArtifact" :run="slideArtifact ? collaborationRuns[slideArtifact.id] : undefined" :running="activeCollaborationId === slideArtifact?.id" :available="collaborationAvailable" />
            <div v-if="slideEvidenceCurrent && activeSlideDraft?.ai_text" class="ai-suggestions"><strong>本页初稿依据 · 请核对</strong><template v-if="activeSlideDraft.ai_evidence?.length"><small v-for="(entry, index) in activeSlideDraft.ai_evidence" :key="`${entry.citation.document_id}-${index}`">{{ entry.citation.title }} {{ entry.citation.version }} · {{ entry.citation.location }}：{{ entry.quote }}</small></template><small v-else>依据原文：{{ activeSlideDraft.ai_quote }}</small></div>
            <div class="slide-canvas" :class="[slidePreviewLayout, { dark: slidePreviewDark, reverse: slidePreviewReverse, strategy: slidePreviewTheme === 'strategy' }]">
              <img v-if="slidePreviewLayout !== 'focus'" class="slide-photo" :class="{ 'source-visual': activeSlideVisual?.source === 'document' }" :src="slidePreviewImage" :alt="activeSlideVisual?.source === 'document' ? '所选资料中的配图' : '通用商务场景配图'" />
              <strong class="slide-brand">{{ slideBrandName }}</strong>
              <div class="slide-content">
                <span class="slide-art-number" aria-hidden="true">{{ String(slideIndex + 1).padStart(2, '0') }}</span>
                <div class="slide-kicker">{{ slideArtifact?.title }}</div>
                <div class="slide-main" :class="{ 'compact-title': activeSlideTitle.length > 22 }"><h2>{{ activeSlideTitle }}</h2><ul v-if="slideReady && slideEvidenceCurrent && activeSlideBullets.length" class="slide-bullets"><li v-for="(bullet, bulletIndex) in activeSlideBullets" :key="bulletIndex">{{ bullet }}</li></ul><p v-else-if="slideReady && slideEvidenceCurrent && activeSlideDraft">{{ activeSlideDraft.evidence_gap ? '待补充证据：本页没有匹配片段。' : activeSlideDraft.text }}</p><p v-if="slideReady && slideEvidenceCurrent && activeSlideDraft?.manual_note" class="slide-manual-preview">人工补充（{{ activeSlideDraft.manual_note_by }}）：{{ activeSlideDraft.manual_note }}</p></div>
              </div>
              <div class="slide-footer"><span class="slide-page-number">{{ String(slideIndex + 1).padStart(2, '0') }} / {{ String(slideOutline.length).padStart(2, '0') }}</span></div>
            </div>
            <div v-if="activeSlideVisual && slidePreviewLayout !== 'focus'" class="slide-visual-credit"><span>{{ activeSlideVisual.source === 'document' ? `资料配图 · ${activeSlideVisual.source_title} ${activeSlideVisual.source_version} · ${activeSlideVisual.source_location}` : `主题配图 · ${activeSlideVisual.source === 'online' ? '在线图片' : '本地素材'}` }}</span><a v-if="activeSlideVisual.source === 'online' && activeSlideVisual.page_url" :href="activeSlideVisual.page_url" target="_blank" rel="noopener noreferrer">{{ activeSlideVisual.photographer }} / Unsplash</a></div>
            <label v-if="slideReady && slideArtifact?.status === 'pending'" class="field-label slide-note-field">本页标题<input v-model="slideOutline[slideIndex]" :aria-label="`第 ${slideIndex + 1} 页标题`" maxlength="100" /></label>
            <p v-if="slideReady && slideEvidenceCurrent && slideArtifact?.section_drafts[slideIndex]?.citation" class="slide-citation">来源：{{ slideArtifact.section_drafts[slideIndex].citation?.title }} {{ slideArtifact.section_drafts[slideIndex].citation?.version }} · {{ slideArtifact.section_drafts[slideIndex].citation?.location }}</p>
            <div v-if="slideReady && slideEvidenceCurrent && slideArtifact?.section_drafts[slideIndex]?.supporting_sources?.length && slideArtifact.section_drafts[slideIndex].supporting_sources!.length > 1" class="comparison-source slide-note-field"><strong>补充来源</strong><div v-for="source in slideArtifact.section_drafts[slideIndex].supporting_sources!.slice(1)" :key="source.citation.document_id"><p class="draft-excerpt">{{ source.text }}</p><p class="draft-citation">{{ source.citation.title }} {{ source.citation.version }} · {{ source.citation.location }}</p></div></div>
            <label v-if="slideReady && slideEvidenceCurrent && slideArtifact?.status === 'pending'" class="field-label slide-note-field">本页人工补充<textarea v-model="slideNoteEdits[slideIndex]" :aria-label="`第 ${slideIndex + 1} 页人工补充`" maxlength="160" rows="2" placeholder="补充汇报说明"></textarea></label>
            <p v-else-if="slideReady && slideEvidenceCurrent && slideArtifact?.section_drafts[slideIndex]?.manual_note" class="manual-note-readonly slide-note-field">人工补充（{{ slideArtifact.section_drafts[slideIndex].manual_note_by }}）：{{ slideArtifact.section_drafts[slideIndex].manual_note }}</p>
            <div v-if="slideReady && !slideEvidenceCurrent" class="evidence-gap slide-warning">提纲已修改，需更新证据后核对。</div>
            <div class="slide-controls"><button class="icon-btn bordered" :disabled="slideIndex === 0" aria-label="上一页" title="上一页" @click="slideIndex--"><ChevronLeft :size="18" /></button><span>{{ slideIndex + 1 }} / {{ slideOutline.length }}</span><button class="icon-btn bordered" :disabled="slideIndex === slideOutline.length - 1" aria-label="下一页" title="下一页" @click="slideIndex++"><ChevronRight :size="18" /></button><div class="spacer"></div><button v-if="slideReady && !slideEvidenceCurrent && slideArtifact?.status === 'pending'" class="button button-quiet" :disabled="workBusy" @click="refreshArtifactEvidence(slideArtifact, slideOutline)">更新证据</button><button v-if="slideArtifact?.status === 'pending' && slideEvidenceCurrent" class="button button-quiet" :disabled="workBusy || !slideNotesDirty" @click="saveNotes(slideArtifact)">{{ slideNotesDirty ? '保存人工补充' : '补充已保存' }}</button><button class="button button-quiet" :disabled="!slideReady || workBusy || (sessionState !== 'demo' && !slideEvidenceCurrent && slideArtifact?.status !== 'completed')" @click="exportArtifact(slideArtifact, slideOutline)"><ArrowDownToLine :size="16" />导出 PPTX</button></div>
            <div class="slide-list"><span>逐页提纲</span><button v-for="(item, index) in slideOutline" :key="index" :class="{ active: slideIndex === index }" @click="slideIndex = index"><small>{{ String(index + 1).padStart(2, '0') }}</small>{{ item }}</button></div>
          </div></section>

        <TasksPage v-else-if="currentView === 'tasks'" v-model:task-filter="taskFilter"
          v-model:task-page="taskPage" :tasks="tasks" :visible-tasks="visibleTasks"
          :paged-tasks="pagedTasks" :page-size="taskPageSize" :demo="sessionState === 'demo'"
          @open="openTask" />

        <section v-else class="page standard-page access-page">
          <div class="notice"><ShieldCheck :size="20" /><div><strong>{{ sessionState === 'demo' ? '当前为界面演示' : '资料访问由服务端授权控制' }}</strong><span>{{ sessionState === 'demo' ? '演示数据仅用于预览界面。' : '上传资料经审核发布；问答和生成文件仅使用当前账号有权访问的资料。关键操作留有本地审计记录，向量检索尚未接入。' }}</span></div></div>
          <div class="governance-grid"><div class="governance-panel"><h2>资料可见范围</h2><div v-for="level in ['内部公开', '部门受限', '机密']" :key="level" class="governance-row"><span class="visibility-tag" :class="level === '机密' ? 'secret' : level === '部门受限' ? 'department' : ''">{{ level }}</span><span>{{ docs.filter(doc => doc.visibility === level).length }} 份可见资料</span></div></div><div class="governance-panel"><h2>审核与审计</h2><div class="governance-row"><span><FileCheck2 :size="18" />发布审核</span><small>{{ sessionState === 'demo' ? '演示模式' : '已接入本地审核' }}</small></div><div class="governance-row"><span><Clock3 :size="18" />授权变更</span><small>{{ sessionState === 'demo' ? '演示模式' : '关键操作已记录' }}</small></div><div class="governance-row"><span><LockKeyhole :size="18" />下载复核</span><small>{{ sessionState === 'demo' ? '演示模式' : '生成文件下载时复核来源权限' }}</small></div></div></div>
          <div v-if="currentUser?.role === 'system_admin'" class="audit-section">
            <div class="audit-heading"><h2>操作记录</h2><button class="button button-quiet" :disabled="auditBusy" @click="refreshAuditEvents">刷新</button></div>
            <div v-if="auditError" class="audit-empty" role="alert">{{ auditError }}</div>
            <div v-else-if="!auditBusy && auditEvents.length === 0" class="audit-empty">暂无操作记录</div>
            <div v-else class="audit-table"><table><thead><tr><th>时间</th><th>操作</th><th>操作者</th><th>资源 ID</th><th>结果</th><th>追踪 ID</th></tr></thead><tbody><tr v-for="event in auditEvents" :key="event.id"><td>{{ new Date(event.occurred_at).toLocaleString('zh-CN') }}</td><td>{{ auditActionLabels[event.action] ?? event.action }}</td><td>{{ event.actor_id }}</td><td>{{ event.resource_id || '—' }}</td><td><span :class="['audit-outcome', event.outcome]">{{ event.outcome === 'success' ? '成功' : '拒绝' }}</span></td><td><code>{{ event.trace_id.slice(0, 12) }}</code></td></tr></tbody></table></div>
          </div>
        </section>
      </main>
    </div>

    <div v-if="pptDialogOpen && sessionState === 'ready'" class="modal-overlay ppt-brief-overlay" @click.self="closePptDialog">
      <div class="modal ppt-brief-modal" role="dialog" aria-modal="true" aria-labelledby="ppt-brief-title" aria-describedby="ppt-brief-description" @keydown.esc.stop.prevent="closePptDialog">
        <div class="modal-top ppt-brief-header">
          <span class="ppt-brief-icon"><Presentation :size="21" /></span>
          <div class="ppt-brief-heading"><h2 id="ppt-brief-title">生成 PPT 初稿</h2><p id="ppt-brief-description">将企业知识转化为结构化演示文稿</p></div>
          <button class="icon-btn" type="button" aria-label="关闭" :disabled="pptSubmitting" @click="closePptDialog"><X :size="19" /></button>
        </div>
        <form class="ppt-brief-form" @submit.prevent="submitPptDialog">
          <div class="ppt-brief-body">
            <section class="ppt-brief-section" aria-labelledby="ppt-sources-label">
              <div class="ppt-section-heading"><h3 id="ppt-sources-label">参考资料</h3><span>已选择 {{ selectedSourceIds.length }} / 10 份文件</span></div>
              <div class="ppt-source-box" :class="{ empty: !selectedSourceIds.length }">
                <div v-if="selectedSourceIds.length" class="ppt-selected-files">
                  <div v-for="id in selectedSourceIds" :key="id" class="ppt-selected-file">
                    <FileText :size="17" /><span :title="docs.find(item => String(item.id) === id)?.title">{{ docs.find(item => String(item.id) === id)?.title || '已选文件' }}<small>{{ docs.find(item => String(item.id) === id)?.type || '文件' }}</small></span>
                    <button type="button" :disabled="pptSubmitting" :aria-label="`移除${docs.find(item => String(item.id) === id)?.title || '文件'}`" @click="selectEditSource(id)"><X :size="15" /></button>
                  </div>
                </div>
                <div v-else class="ppt-source-empty"><FilePlus2 :size="20" /><span><strong>选择知识库文件</strong><small>添加用于生成 PPT 的参考资料</small></span></div>
                <button class="ppt-source-add" type="button" :disabled="pptSubmitting || selectedSourceIds.length >= 10" :aria-expanded="pptFilePickerOpen" aria-controls="ppt-source-picker" @click="pptFilePickerOpen = !pptFilePickerOpen"><Plus :size="15" />{{ selectedSourceIds.length ? '继续添加' : '添加' }}</button>
              </div>
              <div v-if="pptFilePickerOpen" id="ppt-source-picker" class="ppt-source-picker">
                <label class="ppt-source-search"><Search :size="16" /><input v-model="pptFileSearch" type="search" placeholder="搜索有权限的知识库文件" aria-label="搜索知识库文件" /></label>
                <div class="ppt-source-results">
                  <button v-for="doc in pptFilteredDocs" :key="doc.id" type="button" :aria-pressed="selectedSourceIds.includes(String(doc.id))" :disabled="pptSubmitting || (selectedSourceIds.length >= 10 && !selectedSourceIds.includes(String(doc.id)))" @click="selectEditSource(String(doc.id))"><FileText :size="16" /><span :title="doc.title">{{ doc.title }}<small>{{ doc.type }} · {{ doc.area }}</small></span><Check v-if="selectedSourceIds.includes(String(doc.id))" :size="16" /></button>
                  <p v-if="!pptFilteredDocs.length">没有匹配的可选文件</p>
                </div>
              </div>
              <p v-if="!selectedSourceIds.length" class="ppt-source-note">请先选择至少一份有权限的文件。</p>
            </section>
            <div class="ppt-brief-grid">
              <label class="field-label">汇报用途<input v-model="pptPurpose" maxlength="160" required minlength="2" placeholder="例如：季度项目汇报" /></label>
              <label class="field-label">目标受众<input v-model="pptAudience" maxlength="100" required minlength="2" placeholder="例如：部门负责人" /></label>
            </div>
            <label class="field-label ppt-focus-label">内容重点<textarea v-model="pptFocus" maxlength="500" required minlength="2" rows="3" placeholder="例如：突出阶段性成果、核心数据、风险与下一步计划"></textarea></label>
            <section class="ppt-brief-section" aria-labelledby="ppt-pages-label">
              <div class="ppt-section-heading"><h3 id="ppt-pages-label">预计页数</h3><small>最多 10 页，实际页数会随资料量调整</small></div>
              <div class="ppt-page-options" role="group" aria-labelledby="ppt-pages-label"><button v-for="option in [{ value: 'auto', label: '自动' }, { value: '4', label: '4 页' }, { value: '6', label: '6 页' }, { value: '8', label: '8 页' }, { value: '10', label: '10 页' }]" :key="option.value" type="button" :class="{ selected: pptPageCount === option.value }" :aria-pressed="pptPageCount === option.value" :disabled="pptSubmitting" @click="pptPageCount = option.value">{{ option.label }}</button></div>
            </section>
            <section class="ppt-brief-section" aria-labelledby="ppt-theme-label">
              <div class="ppt-section-heading"><h3 id="ppt-theme-label">演示风格</h3><small>封面版式示意，配图随资料变化</small></div>
              <div class="ppt-theme-options" role="group" aria-labelledby="ppt-theme-label">
                <button class="ppt-theme-card" type="button" :class="{ selected: pptTheme === 'brief' }" :aria-pressed="pptTheme === 'brief'" :disabled="pptSubmitting" @click="pptTheme = 'brief'">
                  <span class="ppt-theme-preview brief" aria-hidden="true"><span class="ppt-mini-brand">{{ enterpriseName }}</span><span class="ppt-mini-number">01</span><span class="ppt-mini-copy"><i></i><b>{{ pptPurpose.trim() || '项目汇报' }}</b><em>结构化演示文稿</em></span><span class="ppt-mini-photo"></span><span class="ppt-mini-footer">01 / {{ pptPageCount === 'auto' ? '—' : String(pptPageCount).padStart(2, '0') }}</span></span>
                  <span class="ppt-theme-copy"><strong>简洁汇报</strong><small>清晰直观，适合日常汇报</small></span><Check :size="17" class="ppt-theme-check" />
                </button>
                <button class="ppt-theme-card" type="button" :class="{ selected: pptTheme === 'strategy' }" :aria-pressed="pptTheme === 'strategy'" :disabled="pptSubmitting" @click="pptTheme = 'strategy'">
                  <span class="ppt-theme-preview strategy" aria-hidden="true"><span class="ppt-mini-brand">{{ enterpriseName }}</span><span class="ppt-mini-number">01</span><span class="ppt-mini-copy"><i></i><b>{{ pptPurpose.trim() || '项目汇报' }}</b><em>结构化演示文稿</em></span><span class="ppt-mini-photo"></span><span class="ppt-mini-footer">01 / {{ pptPageCount === 'auto' ? '—' : String(pptPageCount).padStart(2, '0') }}</span></span>
                  <span class="ppt-theme-copy"><strong>战略汇报</strong><small>突出结论、分析与决策</small></span><Check :size="17" class="ppt-theme-check" />
                </button>
              </div>
            </section>
          </div>
          <div class="ppt-brief-footer">
            <span class="ppt-save-note"><FileCheck2 :size="15" />草稿将自动保存至当前会话</span>
            <p v-if="pptSubmitError" class="ppt-submit-error" role="alert">{{ pptSubmitError }}</p>
            <div class="ppt-footer-actions"><button class="button button-quiet" type="button" :disabled="pptSubmitting" @click="closePptDialog">取消</button><button class="button button-primary" type="submit" :disabled="pptSubmitting || !selectedSourceIds.length || questionBusy || conversationLoading || pptPurpose.trim().length < 2 || pptAudience.trim().length < 2 || pptFocus.trim().length < 2"><LoaderCircle v-if="pptSubmitting" :size="16" class="answer-wait-icon" /><Sparkles v-else :size="16" />{{ pptSubmitting ? '正在生成…' : '生成 PPT 初稿' }}</button></div>
          </div>
        </form>
      </div>
    </div>
    <div v-if="activeClarification && sessionState === 'ready'" class="modal-overlay" @click.self="closeClarification">
      <div class="modal clarification-modal" role="dialog" aria-modal="true" aria-labelledby="clarification-title">
        <div class="modal-top"><h2 id="clarification-title">补充一个条件</h2><button class="icon-btn" type="button" aria-label="关闭" @click="closeClarification"><X :size="18" /></button></div>
        <form class="modal-body" @submit.prevent="submitClarification">
          <p class="clarification-prompt">{{ activeClarification.prompt }}</p>
          <div v-if="activeClarification.options.length" class="clarification-options" role="group" :aria-label="activeClarification.field">
            <button v-for="option in activeClarification.options" :key="option" type="button" :class="{ selected: clarificationValue === option }" :aria-pressed="clarificationValue === option" @click="clarificationValue = option">{{ option }}{{ activeClarification.unit }}</button>
          </div>
          <label v-if="activeClarification.input_type === 'number'" class="clarification-input">{{ activeClarification.field }}<span><input v-model="clarificationValue" type="number" min="0" max="100" step="any" required :aria-label="activeClarification.field" /><em>{{ activeClarification.unit }}</em></span></label>
          <div class="modal-actions"><button class="button button-quiet" type="button" @click="closeClarification">稍后填写</button><button class="button button-primary" type="submit" :disabled="!clarificationValue || questionBusy">继续回答</button></div>
        </form>
      </div>
    </div>
    <div v-if="conversationToDelete && sessionState === 'ready'" class="modal-overlay" @click.self="!conversationDeleteBusy && (conversationToDelete = null)">
      <div class="modal conversation-delete-modal" role="dialog" aria-modal="true" aria-labelledby="conversation-delete-title" aria-describedby="conversation-delete-description">
        <div class="modal-top"><h2 id="conversation-delete-title">删除会话</h2><button class="icon-btn" type="button" aria-label="关闭" :disabled="conversationDeleteBusy" @click="conversationToDelete = null"><X :size="19" /></button></div>
        <div class="modal-body"><p id="conversation-delete-description">确定删除“{{ conversationToDelete.title }}”吗？会话消息及从该会话自动提取的长期记忆会被移除，此操作无法撤销。</p><div class="modal-actions"><button class="button button-quiet" type="button" :disabled="conversationDeleteBusy" @click="conversationToDelete = null">取消</button><button class="button button-danger" type="button" :disabled="conversationDeleteBusy" @click="confirmDeleteConversation">{{ conversationDeleteBusy ? '正在删除…' : '删除会话' }}</button></div></div>
      </div>
    </div>
    <div v-if="editPreviewTarget" class="modal-overlay" @click.self="closeEditPreview">
      <div class="modal edit-preview-modal" role="dialog" aria-modal="true" aria-labelledby="edit-preview-title">
        <div class="modal-top"><h2 id="edit-preview-title">文件预览</h2><button class="icon-btn" type="button" aria-label="关闭预览" title="关闭预览" @click="closeEditPreview"><X :size="19" /></button></div>
        <div class="modal-body edit-preview-body">
          <p v-if="editPreviewBusy" class="edit-preview-state"><LoaderCircle class="answer-wait-icon" :size="17" />正在加载预览</p>
          <p v-else-if="editPreviewError" class="edit-preview-state error">{{ editPreviewError }}</p>
          <template v-else-if="editPreviewArtifact">
            <div class="edit-preview-heading"><FileText :size="20" /><div><strong>{{ editPreviewArtifact.title }}</strong><span>{{ editPreviewArtifact.kind.toUpperCase() }} · 待确认草稿 · {{ editPreviewArtifact.section_drafts.length }} 个章节</span></div></div>
            <div class="edit-preview-meta"><span>任务要求</span><p>{{ editPreviewArtifact.goal || '未填写' }}</p><span>来源</span><p>{{ editPreviewArtifact.source_ids.map(id => docs.find(doc => String(doc.id) === id)?.title || id).join('、') }}</p></div>
            <div v-for="(section, index) in editPreviewArtifact.section_drafts" :key="index" class="edit-preview-section"><h3>{{ section.heading }}</h3><small>{{ section.ai_text ? 'AI 草稿' : '来源摘录' }}</small><p>{{ section.ai_text || section.text || '暂无正文内容' }}</p><template v-if="section.ai_text"><small>依据摘录</small><p class="edit-preview-evidence">{{ section.text }}</p></template><p v-if="section.manual_note" class="edit-preview-note">人工补充：{{ section.manual_note }}</p><small v-if="section.citation">{{ section.citation.title }} · {{ section.citation.version }} · {{ section.citation.location }}</small></div>
          </template>
          <template v-else-if="editPreviewDocument">
            <div class="edit-preview-heading"><FileText :size="20" /><div><strong>{{ editPreviewDocument.title }}</strong><span>{{ editPreviewDocument.type }} · {{ editPreviewDocument.area }} · {{ editPreviewDocument.version }}</span></div></div>
            <div class="edit-preview-meta"><span>可见范围</span><p>{{ editPreviewDocument.visibility }}</p><span>负责人</span><p>{{ editPreviewDocument.owner }}</p><span>定位</span><p>{{ editPreviewDocument.page }}</p></div>
            <div class="edit-preview-section"><h3>正文预览</h3><p class="edit-preview-text">{{ editPreviewDocument.preview_text }}</p><small v-if="editPreviewDocument.truncated">仅显示前 6000 字</small></div>
          </template>
        </div>
        <div class="modal-actions edit-preview-actions"><button class="button button-quiet" type="button" @click="closeEditPreview">关闭</button><button class="button button-primary" type="button" :disabled="editPreviewBusy || !!editPreviewError" @click="choosePreviewedFile">{{ editPreviewSelected ? '取消选择' : '选择此文件' }}</button></div>
      </div>
    </div>
    <div v-if="selectedDoc" class="modal-overlay" @click.self="selectedDoc = null">
      <div class="modal document-detail-modal" role="dialog" aria-modal="true" aria-labelledby="document-dialog-title">
        <div class="modal-top"><h2 id="document-dialog-title">资料详情</h2><button class="icon-btn" aria-label="关闭" title="关闭" @click="selectedDoc = null"><X :size="19" /></button></div>
        <div class="modal-body">
          <div class="detail-heading"><span class="file-tile"><FileText :size="20" /></span><div><strong>{{ selectedDoc.title }}</strong><span>{{ selectedDoc.type }} · {{ selectedDoc.area }}</span></div></div>
          <div class="detail-grid"><div><span>可见范围</span><strong>{{ selectedDoc.visibility }}</strong></div><div><span>版本</span><strong>{{ selectedDoc.version }}</strong></div><div><span>负责人</span><strong>{{ selectedDoc.owner }}</strong></div><div><span>定位</span><strong>{{ selectedDoc.page }}</strong></div></div>
          <h3>资料片段</h3><blockquote>{{ selectedDoc.excerpt }}</blockquote>
          <p v-if="!selectedDoc.has_original" class="original-unavailable">{{ sessionState === 'demo' ? '界面演示资料不提供原件下载。' : '这份资料暂无可下载原件，可继续查看片段或针对资料提问。' }}</p>
          <div v-if="selectedDoc.visibility === '机密' && sessionState === 'ready'" class="model-use-approval">
            <strong>AI 处理许可</strong>
            <p v-if="modelUseStatusError">暂时无法核对当前版本的许可状态，请重试。</p>
            <button v-if="modelUseStatusError" class="button button-quiet" type="button" @click="refreshSelectedDocModelUseStatus">重新核对</button>
            <p v-else-if="!modelUseStatus">正在核对当前版本的许可状态…</p>
            <template v-else-if="modelUseStatus.approval_required">
              <p>{{ modelUseStatus.approved ? '当前版本已获准用于模型处理。资料换版后需重新批准。' : '当前版本尚未获准发送给模型服务；资料仍可按权限查看。' }}</p>
              <template v-if="currentUser?.role === 'department_manager' || currentUser?.role === 'knowledge_admin'">
                <template v-if="!modelUseStatus.approved">
                  <label><input v-model="modelUseAcknowledged" type="checkbox" />我已核对当前版本，同意将其内容发送给已配置的模型服务处理</label>
                  <button class="button button-quiet" type="button" :disabled="!modelUseAcknowledged || modelUseBusy" @click="updateModelUseApproval(true)">{{ modelUseBusy ? '处理中' : '批准当前版本' }}</button>
                </template>
                <button v-else class="button button-quiet" type="button" :disabled="modelUseBusy" @click="updateModelUseApproval(false)">{{ modelUseBusy ? '处理中' : '撤销许可' }}</button>
              </template>
            </template>
            <p v-else>当前部署未要求此资料单独审批模型使用。</p>
          </div>
          <div v-if="currentUser && selectedDoc.owner === currentUser.user_id && (currentUser.role === 'department_manager' || currentUser.role === 'knowledge_admin')" class="version-upload"><label class="field-label">提交新版本<input type="file" accept=".pdf,.docx,.pptx,.txt,.md" @change="versionFile = ($event.target as HTMLInputElement).files?.[0] ?? null" /></label><button class="button button-quiet" type="button" :disabled="!versionFile || versionBusy" @click="submitVersion">{{ versionBusy ? '正在提交' : '提交审核' }}</button></div>
          <div class="modal-actions"><button class="button button-quiet" @click="selectedDoc = null">关闭</button><button class="button button-quiet" :disabled="!selectedDoc.has_original || originalBusy" :title="selectedDoc.has_original ? '下载当前版本原件' : '这份资料没有上传原件'" @click="downloadOriginal"><ArrowDownToLine :size="16" />{{ originalBusy ? '下载中' : '下载原件' }}</button><button class="button button-primary" :disabled="collaborationAvailable && selectedDoc.visibility === '机密' && (!modelUseStatus || (modelUseStatus.approval_required && !modelUseStatus.approved))" :title="collaborationAvailable && selectedDoc.visibility === '机密' && modelUseStatus?.approval_required && !modelUseStatus.approved ? '当前版本尚未获准用于 AI 处理' : '针对资料提问'" @click="askAbout(selectedDoc)"><MessageSquareText :size="16" />针对资料提问</button></div>
        </div>
      </div>
    </div>
    <div v-if="uploadOpen" class="modal-overlay" @click.self="!workBusy && (uploadOpen = false)">
      <div class="modal upload-modal" role="dialog" aria-modal="true" aria-labelledby="upload-dialog-title">
        <div class="modal-top"><h2 id="upload-dialog-title">上传资料</h2><button class="icon-btn" type="button" aria-label="关闭" title="关闭" :disabled="workBusy" @click="uploadOpen = false"><X :size="19" /></button></div>
        <form class="modal-body" @submit.prevent="submitUpload">
          <label class="upload-area"><span class="upload-area-icon"><FilePlus2 :size="22" /></span><span class="upload-area-copy"><strong>{{ selectedFile?.name ?? '选择本地文件' }}</strong><small>支持 PDF、DOCX、PPTX、TXT、MD，上传后审核发布</small></span><input type="file" accept=".pdf,.docx,.pptx,.txt,.md" @change="handleFile" /></label>
          <label class="field-label">资料名称<input v-model="uploadName" required /></label>
          <div class="two-fields"><label class="field-label">知识空间<select v-model="uploadArea"><option>制度规范</option><option>产品资料</option><option>项目空间</option></select></label><label class="field-label">可见范围<select v-model="uploadVisibility"><option>内部公开</option><option>部门受限</option><option>机密</option></select></label></div>
          <div class="modal-actions"><button type="button" class="button button-quiet" :disabled="workBusy" @click="uploadOpen = false">取消</button><button type="submit" class="button button-primary" :disabled="workBusy">{{ workBusy ? '正在上传…' : '提交审核' }}</button></div>
        </form>
      </div>
    </div>
    <div v-if="toast" class="toast" role="status">{{ toast }}</div>
  </div>
</template>
