import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, subscribe } from './api';
import './style.css';

const statuses = {
  created: 'Создан', running: 'Обучается', paused: 'На паузе', stopped: 'Остановлен',
  finished: 'Завершён', failed: 'Ошибка', idle: 'Свободен', busy: 'Занят', unavailable: 'Недоступен'
};
const colors = ['#2456bb', '#a04d84', '#008660', '#a46b11', '#674ac2'];
const statusLabel = value => statuses[value] || value;
const decimal = (n, digits = 3) => n == null ? '—' : Number(n).toLocaleString('ru-RU', { maximumFractionDigits: digits });
const percent = n => n == null ? '—' : decimal(n * 100, 1) + '%';

function App() {
  const [experiments, setExperiments] = useState([]);
  const [nodes, setNodes] = useState([]);
  const [page, setPage] = useState('list');
  const [selected, setSelected] = useState([]);
  const [history, setHistory] = useState({});
  const [connection, setConnection] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const activeIds = useRef([]);
  activeIds.current = selected;
  const refreshVersion = useRef(0);

  async function refresh(ids = activeIds.current) {
    const version = ++refreshVersion.current;
    try {
      const [list, workers] = await Promise.all([api('/experiments'), api('/nodes')]);
      const idsOnServer = ids.filter(id => list.some(item => item.id === id));
      const data = await Promise.all(idsOnServer.map(async id => [id, await api('/experiments/' + id + '/metrics')]));
      if (version === refreshVersion.current) {
        setExperiments(list || []);
        setNodes(workers || []);
        setHistory(Object.fromEntries(data.map(([id, points]) => [id, points || []])));
      }
    } catch (failure) {
      if (version === refreshVersion.current) setError(failure.message);
    } finally { setLoading(false); }
  }

  useEffect(() => {
    refresh();
    let pending;
    const disconnect = subscribe(event => {
      if (event.type === 'nodes') setNodes(event.nodes || []);
      else if (['experiment_status', 'step_metrics', 'epoch_metrics'].includes(event.type)) {
        if (!pending) pending = window.setTimeout(() => { pending = undefined; refresh(); }, 350);
      }
    }, connected => {
      setConnection(connected);
      if (connected) refresh();
    });
    const polling = window.setInterval(() => refresh(), 3000);
    return () => { disconnect(); clearInterval(polling); clearTimeout(pending); };
  }, []);

  useEffect(() => { refresh(selected); }, [selected.join(',')]);

  async function run(action) {
    if (busy) return;
    setError('');
    setBusy(true);
    try { await action(); await refresh(); }
    catch (failure) { setError(failure.message); }
    finally { setBusy(false); }
  }

  function showMonitor(ids) {
    setSelected(ids);
    setPage('monitor');
  }

  const monitored = selected.map(id => experiments.find(item => item.id === id)).filter(Boolean);
  return (
    <>
      <header className="topbar">
        <a className="brand" href="#" onClick={event => { event.preventDefault(); setPage('list'); }}>
          <span className="brandMark">G</span> GradFlow
        </a>
        <nav aria-label="Основная навигация">
          {[['list', 'Эксперименты'], ['monitor', 'Мониторинг'], ['recognize', 'Проверка модели']].map(([key, title]) =>
            <button key={key} type="button" className={page === key ? 'navActive' : ''} onClick={() => setPage(key)}>{title}</button>)}
        </nav>
        <span className="connection"><i className={connection ? 'online' : ''} />{connection ? 'На связи' : 'Переподключение'}</span>
      </header>
      <main>
        {error && <div role="alert" className="error">{error}<button onClick={() => setError('')} aria-label="Закрыть сообщение">×</button></div>}
        {page === 'list' && <ExperimentList experiments={experiments} loading={loading} busy={busy}
          create={() => setPage('create')} open={id => showMonitor([id])} compare={showMonitor}
          remove={id => run(async () => { if (window.confirm('Удалить эксперимент и его результаты?')) await api('/experiments/' + id, 'DELETE'); })} />}
        {page === 'create' && <ExperimentForm nodes={nodes} busy={busy} cancel={() => setPage('list')}
          submit={parameters => run(async () => { const result = await api('/experiments', 'POST', parameters); showMonitor([result.id]); })} />}
        {page === 'monitor' && <Monitor experiments={experiments} monitored={monitored} nodes={nodes} history={history} busy={busy}
          pick={id => setSelected([id])} action={(id, op) => run(() => api('/experiments/' + id + '/' + op, 'POST'))}
          recognize={() => setPage('recognize')} />}
        {page === 'recognize' && <Recognize experiments={experiments} initialId={selected[0]} />}
      </main>
    </>
  );
}

function Status({ value }) {
  return <span className={'status ' + value}>{statusLabel(value)}</span>;
}

function ExperimentList({ experiments, loading, busy, create, open, compare, remove }) {
  const [checked, setChecked] = useState([]);
  const selected = checked.filter(id => experiments.some(item => item.id === id));
  return <>
    <div className="heading"><div><h1>Эксперименты</h1><p>Обучение моделей на MNIST</p></div><button className="primary" onClick={create}>Создать эксперимент</button></div>
    <section className="panel">
      <div className="tableTools"><span>{experiments.length} экспериментов</span>
        <button disabled={selected.length < 2} onClick={() => compare(selected)}>Сравнить ({selected.length})</button></div>
      {loading ? <p className="empty">Загрузка…</p> : experiments.length === 0 ? <div className="empty"><h2>Пока нет экспериментов</h2><p>Создай первый эксперимент для обучения сети.</p><button className="primary" onClick={create}>Создать эксперимент</button></div>
        : <div className="tableWrap"><table><thead><tr><th>Название</th><th>Статус</th><th>Оптимизатор</th><th>Эпохи</th><th>Сравнение</th><th>Действия</th></tr></thead>
          <tbody>{experiments.map(item => <tr key={item.id}>
            <td><button className="textButton strong" onClick={() => open(item.id)}>{item.name}</button><small>{item.layer_sizes.join(' → ')}</small></td>
            <td><Status value={item.status} /></td><td>{item.optimizer.toUpperCase()}</td><td>{item.current_epoch} / {item.epochs}</td>
            <td><input type="checkbox" aria-label={'Сравнить ' + item.name} checked={selected.includes(item.id)} onChange={event => setChecked(previous => event.target.checked ? [...previous, item.id] : previous.filter(id => id !== item.id))} /></td>
            <td className="actions"><button onClick={() => open(item.id)}>Открыть</button><button className="dangerText" disabled={busy || ['running', 'paused'].includes(item.status)} onClick={() => remove(item.id)}>Удалить</button></td>
          </tr>)}</tbody></table></div>}
    </section>
  </>;
}

function ExperimentForm({ nodes, busy, cancel, submit }) {
  const [form, setForm] = useState({ name: '', hidden: '64', activation: 'relu', optimizer: 'adam', learning_rate: 0.001, batch_size: 128, epochs: 5, workers: 1 });
  const [error, setError] = useState('');
  const change = (field, value) => setForm(old => ({ ...old, [field]: value }));
  function save(event) {
    event.preventDefault();
    const hidden = form.hidden.trim() ? form.hidden.split(',').map(part => Number(part.trim())) : [];
    if (!hidden.every(n => Number.isSafeInteger(n) && n > 0) || !form.name.trim()) {
      setError('Укажи название и размеры скрытых слоёв положительными целыми числами через запятую.');
      return;
    }
    const { name, activation, optimizer } = form;
    const parameters = { name: name.trim(), layer_sizes: [784, ...hidden, 10], activation, optimizer };
    for (const field of ['learning_rate', 'batch_size', 'epochs', 'workers']) parameters[field] = Number(form[field]);
    if (!Number.isFinite(parameters.learning_rate) || parameters.learning_rate <= 0 ||
        !['batch_size', 'epochs', 'workers'].every(key => Number.isSafeInteger(parameters[key]) && parameters[key] > 0)) {
      setError('Проверь положительные числовые параметры обучения.');
      return;
    }
    setError('');
    submit(parameters);
  }
  const input = (key, label, props = {}) => <label>{label}<input required value={form[key]} onChange={event => change(key, event.target.value)} {...props}/></label>;
  const select = (key, label, options) => <label>{label}<select value={form[key]} onChange={event => change(key, event.target.value)}>{options.map(([value, name]) => <option value={value} key={value}>{name}</option>)}</select></label>;
  return <><div className="heading"><div><h1>Создание эксперимента</h1><p>Архитектура и параметры обучения</p></div><button onClick={cancel}>Назад</button></div>
    <form className="panel form" onSubmit={save}>
      {input('name', 'Название эксперимента', { placeholder: 'Например, MNIST Adam' })}
      {input('hidden', 'Скрытые слои, нейронов', { placeholder: '64, 32', required: false })}
      {select('activation', 'Активация', [['relu', 'ReLU'], ['sigmoid', 'Sigmoid'], ['tanh', 'Tanh']])}
      {select('optimizer', 'Оптимизатор', [['sgd', 'SGD'], ['momentum', 'Momentum'], ['adam', 'Adam']])}
      {input('learning_rate', 'Скорость обучения', { type: 'number', min: '0.000000001', step: 'any' })}
      {input('batch_size', 'Размер батча', { type: 'number', min: 1, step: 1 })}
      {input('epochs', 'Количество эпох', { type: 'number', min: 1, step: 1 })}
      {input('workers', 'Число вычислительных узлов', { type: 'number', min: 1, step: 1 })}
      <div className="formNote">Вход: 784 пикселя · Выход: 10 классов · Доступные узлы: {nodes.filter(node => node.state === 'idle').length}</div>
      {error && <p className="formNote dangerText" role="alert">{error}</p>}
      <div className="formFooter"><button type="button" onClick={cancel}>Отмена</button><button className="primary" disabled={busy}>Создать</button></div>
    </form></>;
}

function Monitor({ experiments, monitored, nodes, history, busy, pick, action, recognize }) {
  const current = monitored.length === 1 ? monitored[0] : null;
  const latest = current ? history[current.id]?.at(-1) : null;
  const outcomes = current ? {
    created: ['start'], running: ['pause', 'stop'], paused: ['resume', 'stop']
  }[current.status] || [] : [];
  const labels = { start: 'Запустить', pause: 'Приостановить', resume: 'Продолжить', stop: 'Остановить' };
  function chart(field, title, display) {
    const byEpoch = new Map();
    for (const item of monitored) {
      for (const point of history[item.id] || []) {
        if (point[field] == null) continue;
        const axis = field === 'loss' ? point.step : point.epoch;
        const row = byEpoch.get(axis) || { axis };
        row['exp' + item.id] = point[field];
        byEpoch.set(axis, row);
      }
    }
    const rows = [...byEpoch.values()].sort((a, b) => a.axis - b.axis);
    return <section className="panel chart"><h2>{title}</h2>{rows.length === 0 ? <div className="empty">Метрики появятся после начала обучения</div> :
      <ResponsiveContainer width="100%" height={260}><LineChart data={rows}><CartesianGrid stroke="#e1e6ee" strokeDasharray="3 3"/>
        <XAxis dataKey="axis" tick={{ fontSize: 12 }} label={{ value: field === 'loss' ? 'Шаг' : 'Эпоха', position: 'insideBottomRight', offset: -3 }}/>
        <YAxis tickFormatter={display} tick={{ fontSize: 12 }} domain={field === 'test_accuracy' ? [0, 1] : ['auto', 'auto']}/>
        <Tooltip formatter={display}/>{monitored.length > 1 && <Legend/>}
        {monitored.map((item, index) => <Line key={item.id} type="monotone" dataKey={'exp' + item.id} name={item.name} stroke={colors[index % colors.length]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false}/>)}
      </LineChart></ResponsiveContainer>}</section>;
  }
  return <>
    <div className="heading"><div><h1>{monitored.length > 1 ? 'Сравнение экспериментов' : 'Мониторинг обучения'}</h1>
      {current && <p>{current.name} · <Status value={current.status}/></p>}</div>
      <div className="actions">{current ? outcomes.map(op => <button key={op} className={op === 'start' || op === 'resume' ? 'primary' : ''} disabled={busy} onClick={() => action(current.id, op)}>{labels[op]}</button>) : null}</div>
    </div>
    <div className="monitorSelect"><label>Эксперимент<select value={current?.id || ''} onChange={event => pick(Number(event.target.value))}><option value="" disabled>Выбрать эксперимент</option>{experiments.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
      {current && ['finished', 'stopped'].includes(current.status) && <button onClick={recognize}>Проверить модель</button>}</div>
    {current?.error && <p className="error">{current.error}</p>}
    {current && <div className="stats">
      {[['Эпоха', current.current_epoch + ' / ' + current.epochs], ['Образцов в секунду', decimal(latest?.samples_per_sec, 0)], ['Скорость обучения', decimal(current.learning_rate, 8)], ['Доступные узлы', nodes.filter(node => node.state !== 'unavailable').length + ' / ' + nodes.length]].map(([label, value]) => <section key={label} className="panel stat"><small>{label}</small><strong>{value}</strong></section>)}
    </div>}
    {monitored.length ? <div className="charts">{chart('loss', 'Функция потерь', value => decimal(value))}{chart('test_accuracy', 'Точность модели', percent)}</div> : <section className="panel empty">Выбери эксперимент для просмотра результатов.</section>}
    <section className="panel nodes"><h2>Вычислительные узлы</h2>{!nodes.length ? <p className="empty">Нет зарегистрированных узлов</p> :
      <div className="tableWrap"><table><thead><tr><th>Узел</th><th>Адрес</th><th>Состояние</th><th>Образцов/с</th><th>Последний ответ</th></tr></thead>
        <tbody>{nodes.map(node => <tr key={node.id}><td>{node.id}</td><td>{node.address}</td><td><Status value={node.state}/></td><td>{decimal(node.samples_per_sec, 0)}</td><td>{new Date(node.last_seen).toLocaleTimeString('ru-RU')}</td></tr>)}</tbody></table></div>}</section>
  </>;
}

function Recognize({ experiments, initialId }) {
  const available = experiments.filter(item => ['stopped', 'finished'].includes(item.status));
  const [model, setModel] = useState(initialId || '');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [drawn, setDrawn] = useState(false);
  const surface = useRef(null);
  const previous = useRef(null);
  useEffect(() => {
    if (!available.some(item => item.id === Number(model))) setModel(available[0]?.id || '');
  }, [available.map(item => item.id).join(',')]);
  useEffect(() => { clear(); }, [model]);

  function clear() {
    const ctx = surface.current?.getContext('2d');
    if (ctx) { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height); }
    previous.current = null;
    setDrawn(false);
    setResult(null);
    setError('');
  }
  function position(event) {
    const canvas = surface.current;
    const rect = canvas.getBoundingClientRect();
    return [(event.clientX - rect.left) * canvas.width / rect.width, (event.clientY - rect.top) * canvas.height / rect.height];
  }
  function draw(event, first = false) {
    if (busy || (!first && previous.current === null)) return;
    const point = position(event);
    const ctx = surface.current.getContext('2d');
    ctx.strokeStyle = '#fff';
    ctx.fillStyle = '#fff';
    ctx.lineWidth = 28;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    if (first) {
      ctx.arc(point[0], point[1], 14, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      ctx.moveTo(...previous.current);
      ctx.lineTo(...point);
      ctx.stroke();
    }
    previous.current = point;
    setDrawn(true);
    setResult(null);
  }
  function pixels() {
    const full = surface.current;
    const data = full.getContext('2d').getImageData(0, 0, full.width, full.height).data;
    let left = full.width, right = 0, top = full.height, bottom = 0;
    for (let y = 0; y < full.height; y++) for (let x = 0; x < full.width; x++) {
      if (data[(y * full.width + x) * 4] > 0) { left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y); }
    }
    if (left > right) return null;
    const width = right - left + 1, height = bottom - top + 1;
    const scale = 20 / Math.max(width, height);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 28;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, 28, 28);
    ctx.drawImage(full, left, top, width, height, (28 - width * scale) / 2, (28 - height * scale) / 2, width * scale, height * scale);
    const resized = ctx.getImageData(0, 0, 28, 28).data;
    // MNIST images are centered by intensity-weighted center of mass.
    let mass = 0, weightedX = 0, weightedY = 0;
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
      const intensity = resized[(y * 28 + x) * 4];
      mass += intensity;
      weightedX += intensity * x;
      weightedY += intensity * y;
    }
    if (mass === 0) return null;
    const centered = document.createElement('canvas');
    centered.width = centered.height = 28;
    const target = centered.getContext('2d');
    target.fillStyle = '#000';
    target.fillRect(0, 0, 28, 28);
    target.drawImage(canvas, Math.round(13.5 - weightedX / mass), Math.round(13.5 - weightedY / mass));
    const pixels = target.getImageData(0, 0, 28, 28).data;
    return Array.from({ length: 784 }, (_, index) => pixels[index * 4] / 255);
  }
  async function recognizeDigit() {
    const values = pixels();
    if (!values || !model) return;
    setBusy(true);
    setError('');
    try { setResult(await api('/experiments/' + model + '/recognize', 'POST', { pixels: values })); }
    catch (failure) { setError(failure.message); }
    finally { setBusy(false); }
  }
  return <><div className="heading"><div><h1>Проверка модели</h1><p>Нарисуй цифру и сравни вероятности классов</p></div></div>
    <label className="modelSelect">Обученная модель<select disabled={busy || !available.length} value={model} onChange={event => setModel(event.target.value)}>
      {!available.length && <option value="">Нет обученных моделей</option>}{available.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}</select></label>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="recognition">
      <section className="panel drawing"><h2>Холст</h2><canvas ref={surface} width={280} height={280} aria-label="Холст для рисования цифры"
        onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); draw(event, true); }}
        onPointerMove={event => draw(event)} onPointerUp={() => { previous.current = null; }} onPointerCancel={() => { previous.current = null; }}/>
        <div className="actions"><button disabled={busy} onClick={clear}>Очистить</button><button className="primary" disabled={!drawn || !model || busy} onClick={recognizeDigit}>{busy ? 'Распознавание…' : 'Распознать'}</button></div></section>
      <section className="panel probabilities"><h2>{result ? 'Результат: цифра ' + result.digit : 'Вероятности по классам'}</h2>
        {result ? <div className="bars">{result.probabilities.map((value, index) => <div key={index}><b>{index}</b><progress max="1" value={value}/><span>{percent(value)}</span></div>)}</div> : <p className="empty">Результат появится после распознавания.</p>}
      </section>
    </div></>;
}

createRoot(document.getElementById('root')).render(<App/>);
