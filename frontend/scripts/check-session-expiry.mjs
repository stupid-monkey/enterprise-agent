import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { transform } from 'esbuild'

const source = await readFile(new URL('../src/auth.ts', import.meta.url), 'utf8')
const { code } = await transform(source, { loader: 'ts', format: 'esm' })
const auth = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`)
const values = new Map()
globalThis.sessionStorage = {
  getItem: key => values.get(key) ?? null,
  setItem: (key, value) => values.set(key, value),
  removeItem: key => values.delete(key),
}
globalThis.window = new EventTarget()
const events = []
window.addEventListener(auth.sessionExpiredEvent, () => events.push('expired'))

const unauthorized = () => new Response(JSON.stringify({ status: 'error', code: 'UNAUTHENTICATED' }),
  { status: 401, headers: { 'Content-Type': 'application/json' } })

sessionStorage.setItem('enterprise-agent-demo-token', 'expired-token')
globalThis.fetch = async () => unauthorized()
await assert.rejects(auth.listConversations(), /登录已失效/)
assert.equal(auth.savedToken(), null)
assert.equal(events.length, 1)

sessionStorage.setItem('enterprise-agent-demo-token', 'stream-token')
await assert.rejects(auth.streamConversationAnswer('你好', null, 'extract', null, () => {}),
  /登录已失效/)
assert.equal(auth.savedToken(), null)
assert.equal(events.length, 2)

sessionStorage.setItem('enterprise-agent-demo-token', 'old-token')
let answerOldRequest
globalThis.fetch = () => new Promise(resolve => { answerOldRequest = resolve })
const oldRequest = auth.listConversations()
sessionStorage.setItem('enterprise-agent-demo-token', 'new-token')
answerOldRequest(unauthorized())
await assert.rejects(oldRequest, /登录已失效/)
assert.equal(auth.savedToken(), 'new-token')
assert.equal(events.length, 2)

globalThis.fetch = async () => new Response(JSON.stringify({ status: 'error', code: 'INVALID_CREDENTIALS' }),
  { status: 401, headers: { 'Content-Type': 'application/json' } })
await assert.rejects(auth.login('user', 'wrong'), /账号或密码错误/)
assert.equal(auth.savedToken(), 'new-token')
assert.equal(events.length, 2)

console.log('Session expiry checks passed')
