'use strict';
const $ = (id) => document.getElementById(id);
const models = ['SparseDrive', 'SimWAM'],
  colors = ['#60dcca', '#ffaa64'];
const keys = Object.keys(DATA);
const names = {
  lead_brake: '前车制动',
  cutin: '左侧切入',
  cutout: '前车切出',
  lead_cruise: '匀速巡航',
  follower: '后车跟随',
};
const modes = {
  cruise: '巡航',
  brake: '制动',
  lane_change: '换道',
  follow: '跟随',
  yield_brake: '让行制动',
  emergency_brake: '紧急制动',
  reactive: '响应',
};
const fmt = (n, d = 2) => (n == null ? '—' : n.toFixed(d));
let page = 'live',
  caseId = keys[0],
  step = 0,
  future = false,
  roadView = false,
  split = false,
  timer = null,
  rate = 1;
let selection = [0, 1];
const selected = (k) => selection.map((i) => DATA[k].models[i]);
const pair = () => selected(caseId);
const at = () => pair().map((m) => m.frames[step]);
const end = () => pair()[0].frames.length - 1;
const dist = (k) => DATA[k].spec.case.spawn.forward_m;
const source = DATA[caseId].spec;
$('scene').textContent = source.scene;
$('source').textContent = '3DGS　/　迭代 ' + source.iteration.toLocaleString();
$('count').textContent = String(keys.length).padStart(2, '0');
function icon(k) {
  const start = k === 'cutin' ? 9 : 23,
    y = k === 'follower' ? 35 : 11;
  const path = { cutin: 'M9 10Q9 19 23 24V29', cutout: 'M23 8Q23 14 9 20V26' }[k];
  return `<svg viewBox="0 0 42 46"><path d="M3 0V46M39 0V46" stroke="#536276"/>
 <path d="M16 0V46M31 0V46" stroke="#67778c" stroke-dasharray="5 5"/>
 <rect x="19" y="${k === 'follower' ? 6 : 30}" width="8" height="12" rx="2" fill="#64e3ce"/>
 ${path ? '<path d="' + path + '" fill="none" stroke="#ffab68" stroke-width="1.6" stroke-dasharray="3 2"/>' : ''}
 <rect x="${start - 4}" y="${y - 6}" width="8" height="12" rx="2" fill="#f47672"/>
 ${k === 'lead_brake' ? '<path stroke="#ff9988" stroke-width="2" d="M18 20H28M19 24H27"/>' : ''}</svg>`;
}
$('cases').innerHTML = keys
  .map(
    (k) =>
      `<button data-case="${k}">${icon(k)}<span><b>${names[k]}</b><span class="small">${dist(k) < 0 ? '后方' : '前方'} ${Math.abs(dist(k))} m　·　${k === 'follower' ? '响应' : '脚本'}</span></span></button>`,
  )
  .join('');
function choose(k) {
  stop();
  caseId = k;
  step = Math.round(end() * 0.75);
  roadView = k === 'follower';
  future = false;
  for (const v of ['road', 'future', 'path'])
    $(v).classList.toggle('on', v === (roadView ? 'road' : 'path'));
  $('metric').value = k === 'follower' ? 'nv' : 'left';
  document
    .querySelectorAll('[data-case]')
    .forEach((b) => b.classList.toggle('on', b.dataset.case === k));
  $('seek').max = end();
  $('ticks').innerHTML = Array.from(
    { length: end() - 1 },
    (_, i) => `<span style="left:${(100 * (i + 1)) / end()}%"></span>`,
  ).join('');
  show('live');
}
document.querySelectorAll('[data-case]').forEach((b) => (b.onclick = () => choose(b.dataset.case)));
function show(name) {
  stop();
  page = name;
  for (const [id, section] of [
    ['live', 'replay'],
    ['total', 'scores'],
    ['how', 'docs'],
  ]) {
    $(id).classList.toggle('on', id === page);
    $(section).hidden = id !== page;
  }
  $('modes').hidden = name !== 'live';
  $('over').textContent =
    name === 'live'
      ? 'SCENARIO　/　' + String(keys.indexOf(caseId) + 1).padStart(2, '0')
      : name === 'total'
        ? 'EVALUATION　/　02'
        : 'DEVELOPER　/　03';
  const e = DATA[caseId].spec.case.events[0];
  const note = e
    ? e.type === 'brake'
      ? `${e.start_s} s 后以 ${e.acceleration_mps2} m/s² 制动 ${e.duration_s} s`
      : `${e.start_s} s 后开始换道，持续 ${e.duration_s} s`
    : caseId === 'follower'
      ? '后车按车距与 TTC 实时响应'
      : '前车保持初始速度';
  $('name').innerHTML =
    name === 'live'
      ? names[caseId] + '<small>' + note + '</small>'
      : name === 'total'
        ? '同场景评估'
        : '闭环仿真架构';
  if (name === 'live') draw();
}
['live', 'total', 'how'].forEach((id) => ($(id).onclick = () => show(id)));
function chart(id, lines, cursor, axis, mark = true) {
  const all = lines.flat(),
    xs = all.map((p) => p[0]),
    ys = all.map((p) => p[1]);
  const xmin = Math.min(0, ...xs),
    xmax = Math.max(1, ...xs),
    lo = Math.min(0, ...ys),
    hi = Math.max(0, ...ys);
  const pad = Math.max((hi - lo) * 0.1, 0.05),
    min = lo - pad,
    max = hi + pad;
  const X = (x) => 49 + (441 * (x - xmin)) / (xmax - xmin),
    Y = (y) => 145 - ((y - min) / (max - min)) * 128;
  let g = '';
  for (let i = 0; i <= 4; i++) {
    const v = min + ((max - min) * i) / 4,
      t = xmin + ((xmax - xmin) * i) / 4;
    g += `<path d="M49 ${Y(v)}H490" stroke="#2c3b4e"/><text x="41" y="${Y(v) + 4}" text-anchor="end">${fmt(v, max - min < 5 ? 2 : 1)}</text><text x="${X(t)}" y="165" text-anchor="middle">${fmt(t, axis === 's' ? 1 : 0)}${axis}</text>`;
  }
  if (lo < 0) g += `<path d="M49 ${Y(0)}H490" stroke="#687c93" stroke-dasharray="4 4"/>`;
  if (mark && axis === 's')
    g += `<path d="M${X(lines[0][cursor][0])} 13V146" stroke="#b6c9da" stroke-dasharray="3 3"/>`;
  lines.forEach((points, j) => {
    const toPath = (ps) => ps.map(([a, b]) => X(a) + ',' + Y(b)).join(' ');
    const active = mark ? points.slice(0, cursor + 1) : points;
    g += `<polyline points="${toPath(points)}" stroke="${colors[j]}" opacity=".48" stroke-width="2" stroke-dasharray="4 4" fill="none"/><polyline points="${toPath(active)}" stroke="${colors[j]}" stroke-width="2.5" fill="none" stroke-linejoin="round"/>`;
    points.forEach(([x, y], idx) => {
      g += `<circle cx="${X(x)}" cy="${Y(y)}" r="${idx === active.length - 1 ? 4.6 : 2.3}" fill="${colors[j]}" stroke="#131d2a"><title>${models[j]}　${fmt(x)}${axis} / ${fmt(y)}</title></circle>`;
    });
  });
  $(id).innerHTML =
    `<svg viewBox="0 0 514 177" fill="#92a8be" font-size="11" font-family="Consolas,monospace">${g}</svg>`;
}
function drawRoad() {
  const frames = at();
  const low = Math.floor((Math.min(-6, ...frames.map((f) => f.rel)) - 4) / 10) * 10;
  const high = Math.ceil((Math.max(6, ...frames.map((f) => f.rel)) + 6) / 10) * 10;
  const x = (s) => 45 + (452 * (s - low)) / (high - low);
  let body = '';
  frames.forEach((f, i) => {
    const y = 44 + i * 76,
      car = (pos, l, col, len) => {
        const a = x(pos - len / 2),
          w = x(len) - x(0),
          top = y - l * 5 - 5;
        return `<g><rect x="${a}" y="${top}" width="${w}" height="10" rx="3" fill="${col}"/><rect x="${a + w * 0.22}" width="${w * 0.5}" y="${top + 1}" height="8" rx="2" fill="#132135" opacity=".75"/></g>`;
      };
    body += `<rect x="45" y="${y - 31}" width="452" height="62" rx="5" fill="#202f40"/><text x="17" y="${y + 4}" font-size="15" fill="${colors[i]}">${i ? 'B' : 'A'}</text>`;
    for (const l of [-1.75, 1.75])
      body += `<path d="M45 ${y + l * 5}H497" stroke="#58708b" stroke-dasharray="7 6"/>`;
    body +=
      `<path d="M${x(0)} ${y - 31}v62" stroke="#647d98"/>` +
      car(1.5, f.left, colors[i], 4.08) +
      car(f.rel, f.nl, '#ff7875', 4.3);
  });
  for (let s = low; s <= high; s += 10)
    body += `<text text-anchor="middle" x="${x(s)}" y="169">${s}m</text>`;
  $('traj').innerHTML = `<svg viewBox="0 0 514 177" font-size="11" fill="#aabacf">${body}</svg>`;
  $('trajNote').textContent = 'A / B 对应两侧实验，红色为 SUV。向右行驶，车道为示意。';
  $('chartTitle').textContent = '双车位置';
}
function plots() {
  const key = $('metric').value;
  chart(
    'trace',
    pair().map((m) => m.frames.map((f) => [f.t, f[key]])),
    step,
    's',
  );
  $('traceNote').textContent =
    '点击图表定位时间　·　' +
    at()
      .map((q, j) => models[j] + ' ' + fmt(q[key]))
      .join('　/　');
  if (roadView) {
    drawRoad();
    return;
  }
  $('chartTitle').textContent = future ? '自车系规划 · m' : '参考线坐标 · m';
  const path = future
    ? at().map((q) => [[0, 0], ...q.plan])
    : pair().map((m) => m.frames.map((f) => [f.s, f.left]));
  chart('traj', path, step, 'm', !future);
  $('trajNote').textContent = future
    ? '各自当前车头朝前，左为正。取前 6 点用于跟踪。'
    : '横轴为前进距离，纵轴左正右负。虚线为回合后续实测。';
}
function draw() {
  const [a, b] = at();
  $('seek').value = step;
  $('seek').style.background = `linear-gradient(90deg,var(--a) ${(100 * step) / end()}%,#37475b 0)`;
  $('clock').textContent = fmt(a.t) + ' / ' + fmt(pair()[0].frames.at(-1).t) + ' s';
  [a, b].forEach((f, j) => {
    $('im' + j).src = f.img;
    $('label' + j).textContent = 'FRONT　/　' + String(f.frame).padStart(3, '0');
    const cells = [
      ['车速 m/s', f.v],
      ['横偏 m', f.left],
      ['纵距 m', f.gap],
      ['TTC s', f.ttc],
    ];
    $('metrics' + j).innerHTML = cells
      .map(
        ([k, v], i) =>
          `<div><small>${k}</small><b class="${i === 3 && v !== null && v < 3 ? 'warn' : ''}">${fmt(v)}</b></div>`,
      )
      .join('');
  });
  $('base').src = b.img;
  $('clip').src = a.img;
  const agent = [a, b].map((f) => (modes[f.mode] || f.mode) + ' ' + fmt(f.nv, 1) + ' m/s');
  $('event').innerHTML =
    '<b>目标 SUV</b>' +
    (caseId === 'follower' ? 'A　' + agent[0] + '　 /　 B　' + agent[1] : agent[0]) +
    '　·　' +
    ([a, b].some((f) => f.hit)
      ? '<span class="warn">检测到目标框重叠</span>'
      : [a, b].some((f) => f.ttc != null && f.ttc < 3)
        ? '<span class="warn">TTC 低于 3 s</span>'
        : '第 ' + (step + 1) + ' / ' + (end() + 1) + ' 帧') +
    (split ? '　·　拖动白线对比，左右为同一时刻的两次仿真' : '');
  plots();
}
function stop() {
  clearInterval(timer);
  timer = null;
  $('play').textContent = '▶';
}
function play() {
  if (timer) {
    stop();
    return;
  }
  if (step === end()) {
    step = 0;
    draw();
  }
  $('play').textContent = 'Ⅱ';
  timer = setInterval(() => {
    step++;
    draw();
    if (step === end()) stop();
  }, 500 / rate);
}
function seek(n) {
  stop();
  step = Math.max(0, Math.min(end(), n));
  draw();
}
$('play').onclick = play;
$('prev').onclick = () => seek(step - 1);
$('next').onclick = () => seek(step + 1);
$('seek').oninput = (e) => seek(+e.target.value);
$('rate').onclick = () => {
  rate = rate === 2 ? 0.5 : rate * 2;
  $('rate').textContent = rate + '×';
  if (timer) {
    stop();
    play();
  }
};
$('trace').onclick = (e) => {
  const r = $('trace').getBoundingClientRect();
  seek(Math.round(((((e.clientX - r.left) / r.width) * 514 - 49) / 441) * end()));
};
$('metric').onchange = plots;
for (const id of ['future', 'path', 'road'])
  $(id).onclick = () => {
    future = id === 'future';
    roadView = id === 'road';
    $('road').classList.toggle('on', roadView);
    $('future').classList.toggle('on', future);
    $('path').classList.toggle('on', !future && !roadView);
    plots();
  };
for (const id of ['dual', 'wipe'])
  $(id).onclick = () => {
    split = id === 'wipe';
    $('dual').classList.toggle('on', !split);
    $('wipe').classList.toggle('on', split);
    $('cams').hidden = split;
    $('split').hidden = !split;
    draw();
  };
$('dividerInput').oninput = () => {
  const v = $('dividerInput').value;
  $('clip').style.clipPath = 'inset(0 ' + (100 - v) + '% 0 0)';
  $('divider').style.left = v + '%';
};
$('dividerInput').oninput();
document.onkeydown = (e) => {
  if (e.target.matches('select,input') || e.ctrlKey || e.metaKey || e.altKey) return;
  if (keys[+e.key - 1]) choose(keys[+e.key - 1]);
  if (page !== 'live') return;
  if (e.code === 'Space') {
    e.preventDefault();
    play();
  }
  if (e.key === 'ArrowRight') seek(step + 1);
  if (e.key === 'ArrowLeft') seek(step - 1);
};
function summary() {
  const main = keys.filter((k) => k !== 'follower'),
    cases = main.length ? main : keys;
  const rows = [];
  const mean = (j, key) =>
    cases.reduce((s, k) => s + selected(k)[j].metrics[key], 0) / cases.length;
  $('scores').innerHTML =
    '<div class="cards">' +
    models
      .map(
        (name, j) =>
          `<div class="panel ${j ? 'b' : 'a'}"><b><i></i>${name}</b><strong>${fmt(mean(j, 'mae'), 3)} m</strong>平均横向偏差　·　前进 ${fmt(mean(j, 'progress'))} m　·　回报 ${fmt(mean(j, 'reward'), 3)}</div>`,
      )
      .join('') +
    '</div>';
  for (const k of keys)
    selected(k).forEach((m, j) => {
      const r = m.metrics;
      rows.push(
        `<tr><td><button data-open="${k}">${names[k]} ↗</button></td><td class="${j ? 'b' : 'a'}">${models[j]}</td><td>${fmt(r.mae, 3)}</td><td>${fmt(r.end)}</td><td>${fmt(r.progress)}</td><td class="${r.ttc != null && r.ttc < 3 ? 'warn' : ''}">${fmt(r.ttc)}</td><td>${fmt(r.headway)}</td><td>${r.hit ? '有' : '无'}</td><td>${fmt(r.reward, 3)}</td></tr>`,
      );
    });
  const note = pair().some((m) => m.patch)
    ? '<p>已加载训练参数。请结合训练回合数和场景范围判断效果。单次更新仅用于确认训练和复评流程。</p>'
    : '';
  $('scores').innerHTML +=
    `<div class="panel block"><h2>回合指标</h2>${note}<p>均值使用 ${cases.length} 组${main.length ? '前车' : '后车'}场景。点击场景名返回该组回放。</p><table><tr><th>场景</th><th>模型</th><th>MAE m</th><th>终点偏差 m</th><th>前进 m</th><th>最小 TTC s</th><th>最小时距 s</th><th>重叠</th><th>回报</th></tr>${rows.join('')}</table>
 <p>纵距按日志路径投影扣除近似车长，侧方车辆也显示纵向投影。TTC 只对横向距离小于 1.9 m 且正在接近的前车计算，横杠表示不适用。重叠仅检查规划采样帧上的目标 SUV。</p>
 <p>参考线是原始自车日志。两侧使用相同的初始状态、时间序列与控制器，模型的摄像头数量、训练域、计算精度不同。单场景结果不能证明泛化或实际道路安全性。</p></div>`;
  document
    .querySelectorAll('[data-open]')
    .forEach((b) => (b.onclick = () => choose(b.dataset.open)));
}
$('download').onclick = () => {
  const cols = ['t', 'frame', 'v', 'left', 's', 'gap', 'ttc', 'nv', 'mode', 'ms', 'hit'],
    csv = ['scenario,model,' + cols.join(',')];
  for (const k of keys)
    selected(k).forEach((m, j) =>
      m.frames.forEach((f) => csv.push([k, models[j], ...cols.map((c) => f[c])].join(','))),
    );
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv.join('\n')], { type: 'text/csv' }));
  a.download = 'DrivingSim-timeline.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
};
$('docs').innerHTML =
  `<div class="panel block"><h2>一个环境，两套模型适配器</h2><div class="flow"><div>01　场景初始化<small>actors.py · traffic.py<br>日志路径与 SUV 行为</small></div><div>02　3DGS 渲染<small>renderer.py → sg_worker.py<br>从当前位姿生成相机图像</small></div><div>03　模型决策<small>policies/ · 各自的环境<br>转换到前向、左向坐标</small></div><div>04　环境推进<small>env.step → geometry.py<br>执行 0.5 s，返回下一帧</small></div></div>
<p>每一步回到渲染器。自车以不超过 50 ms 的子步更新，后车场景在相同子步响应。回合结束后，训练器读取奖励并更新模型。渲染器跨回合复用。</p>
<div class="flow a"><div>SparseDrive<small>3 路 · 704 × 256<br>历史 4 帧预热</small></div><div>规划头<small>直行分支 6 条候选<br>碰撞重评分后选择 1 条</small></div><div>传感器 → 自车<small>虚拟雷达前移 0.986 m<br>还原 6 个自车轨迹点</small></div></div>
<div class="flow b"><div>SimWAM<small>单前视 · 672 × 384<br>真实文本缓存与 8 维自车状态</small></div><div>视频与动作专家<small>INT8 存储视频线性层<br>BF16 计算，2 步流推理</small></div><div>轨迹反归一化<small>预测 8 点，取前 6 点跟踪<br>自车参考点近似为 Waymo 原点</small></div></div></div>
<div class="panel block"><h2>在已有训练进程里采样</h2><pre>from drivingsim import DrivingEnv, settings, scenario
from drivingsim.training import groups

with DrivingEnv(settings("waymo002.json"), work_dir) as env:
    for case, stats in groups(env, policy, size=6):
        trainer.update(stats)</pre><p>policy 是绑定现有模型的适配器。训练器负责采样动作、保存对数概率与梯度更新。评估模式才落盘每一帧图像。详细入口和训练示例见仓库 README。</p></div>`;
function updatePair() {
  stop();
  selection = Array.from($('pairSelect').value, Number);
  pair().forEach((m, j) => {
    const sparse = selection[j] % 2 === 0;
    const same = selection[0] % 2 === selection[1] % 2;
    const label = m.patch ? (sparse ? ' + LoRA' : ' + Bias') : '';
    const ambiguous = same && !!pair()[0].patch === !!pair()[1].patch;
    models[j] =
      (sparse ? 'SparseDrive' : 'SimWAM') +
      label +
      (ambiguous ? (j ? ' · B' : ' · A') : same && !m.patch ? ' · 原始' : '');
    const title = $('planner' + j);
    title.replaceChildren(document.createElement('i'), models[j]);
    title.title = m.patch || '';
    title.nextElementSibling.textContent = sparse ? 'Stage 2 · 3 路输入' : 'NAVSIM · 单前视';
    document.querySelectorAll('.tag')[j].textContent = models[j];
    document
      .querySelectorAll('.legend span')
      [j].replaceChildren(document.createElement('i'), models[j]);
    $('im' + j).alt = $(j ? 'base' : 'clip').alt = models[j] + ' 自车前视';
  });
  summary();
  if (page === 'live') draw();
}
$('pairSelect').hidden = DATA[caseId].models.length !== 4;
if (!$('pairSelect').hidden) {
  const tags = DATA[caseId].models.map((m) => !!m.patch);
  const standard = !tags[0] && !tags[1] && tags[2] && tags[3];
  $('pairSelect').options[0].text = standard ? '两模型 · 基线' : '两模型 · 第一组';
  $('pairSelect').options[1].text = standard ? '两模型 · 训练后' : '两模型 · 第二组';
}
$('pairSelect').onchange = updatePair;
updatePair();
choose(keys[0]);
