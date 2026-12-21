const configuredBase = import.meta.env.VITE_API_BASE || '';
const base = configuredBase.replace(/\/$/, '');

export async function api(path, method = 'GET', body) {
  const response = await fetch(base + '/api/v1' + path, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body)
  });
  if (!response.ok) {
    const details = await response.json().catch(() => null);
    throw new Error(details?.error?.message || 'Ошибка HTTP ' + response.status);
  }
  return response.status === 204 ? undefined : response.json();
}

export function subscribe(onEvent, onConnection) {
  let socket;
  let timer;
  let disposed = false;
  function connect() {
    const url = new URL(base + '/api/v1/ws', window.location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    socket = new WebSocket(url);
    socket.onopen = () => onConnection(true);
    socket.onmessage = event => {
      try { onEvent(JSON.parse(event.data)); } catch (error) { console.error(error); }
    };
    socket.onclose = () => {
      if (!disposed) {
        onConnection(false);
        timer = window.setTimeout(connect, 1500);
      }
    };
    socket.onerror = () => socket.close();
  }
  connect();
  return () => {
    disposed = true;
    window.clearTimeout(timer);
    socket?.close();
  };
}
