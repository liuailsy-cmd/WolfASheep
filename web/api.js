/** HTTP 客户端：负责对局标识、请求版本和 JSON 错误，不计算棋盘。 */
export class GameApi {
  /** 可注入请求函数与基础路径；包装 fetch 保留 Window 接收者，避免非法调用。 */
  constructor(base = new URL('api/games', window.location.href),
              transport = (url, options) => globalThis.fetch(url, options)) {
    this.base = String(base); this.transport = transport;
  }
  /** 执行统一请求，失败时保留服务端错误并附带状态码。 */
  async request(url, body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 60000);
    let response;
    try {
      response = await this.transport(url, body === undefined ? {signal: controller.signal} : {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body), signal: controller.signal,
      });
    } finally { clearTimeout(timer); }
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.error || '服务请求失败'); error.status = response.status;
      throw error;
    }
    return data;
  }
  /** 创建新对局，仅传用户选项。 */
  create(side, agent) { return this.request(this.base, {side, agent}); }
  /** 获取持久化快照，用于刷新恢复及冲突后同步。 */
  get(id) { return this.request(`${this.base}/${encodeURIComponent(id)}`); }
  /** 提交操作及服务端版本号，棋盘状态不由浏览器上报。 */
  command(snapshot, action, body = {}) {
    return this.request(`${this.base}/${encodeURIComponent(snapshot.id)}/${action}`,
      {...body, version: snapshot.version});
  }
}
