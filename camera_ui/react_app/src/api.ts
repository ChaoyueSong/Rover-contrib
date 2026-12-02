function trimTrailingSlash(url: string): string {
  return url.replace(/\/+$/, '')
}

function fastApiBaseUrl(): string {
  const params = new URLSearchParams(window.location.search)
  const override = params.get('api') || params.get('fastapi')
  if (override) return trimTrailingSlash(override)
  return `http://${window.location.hostname || 'localhost'}:${__FASTAPI_PORT__}`
}

export function apiUrl(path: string): string {
  if (/^https?:\/\//.test(path)) return path
  return `${fastApiBaseUrl()}${path.startsWith('/') ? path : `/${path}`}`
}

export function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  return fetch(apiUrl(path), init)
}
