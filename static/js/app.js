/* ══════════════════════════════════════════════
   EduPredict — Frontend JS
   ══════════════════════════════════════════════ */

const TAB_TITLES = {
  dashboard:'Dashboard Overview', predict:'Predict Student Performance',
  classes:'My Classes', models:'ML Models & Metrics',
  features:'Feature Insights', about:'About the Project',
};

let charts = {};
let currentClassId   = null;
let editingClassId   = null;
let editingStudentId = null;

// ── TABS ──────────────────────────────────────
function showTab(name, el) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (el) el.classList.add('active');
  document.getElementById('topbar-title').textContent = TAB_TITLES[name] || '';
  if (name === 'models' && !charts['metricsChart']) loadModels();
  if (name === 'features' && !charts['featureChart']) loadFeatures();
}

// ── AUTH ──────────────────────────────────────
async function loadUser() {
  const res  = await fetch('/api/auth/me');
  if (!res.ok) { window.location.href='/login'; return; }
  const user = await res.json();
  document.getElementById('userNameDisplay').textContent  = user.username;
  document.getElementById('userEmailDisplay').textContent = user.email;
  document.getElementById('userAvatar').textContent = user.username[0].toUpperCase();
}

async function doLogout() {
  await fetch('/api/auth/logout', {method:'POST'});
  window.location.href = '/login';
}

// ── SLIDER ────────────────────────────────────
function updateSlider(id) {
  document.getElementById(id+'-val').textContent = document.getElementById(id).value;
}

// ── CHART DEFAULTS ────────────────────────────
const CD = {
  plugins:{ legend:{ labels:{ color:'#7c8299', font:{size:11} } } },
  scales:{ x:{ ticks:{color:'#7c8299'}, grid:{color:'#2a3049'} },
            y:{ ticks:{color:'#7c8299'}, grid:{color:'#2a3049'} } }
};
function killChart(id) { if(charts[id]){ charts[id].destroy(); delete charts[id]; } }

// ── DASHBOARD ─────────────────────────────────
async function loadDashboard() {
  const [myStats, mlStats] = await Promise.all([
    fetch('/api/my_stats').then(r=>r.json()),
    fetch('/api/dataset_stats').then(r=>r.json()),
  ]);

  document.getElementById('s-classes').textContent  = myStats.classes;
  document.getElementById('s-students').textContent = myStats.students;
  document.getElementById('s-accuracy').textContent = mlStats.best_accuracy + '%';
  document.getElementById('s-atrisk').textContent   = myStats.risk_high;
  document.getElementById('r-low').textContent      = myStats.risk_low;
  document.getElementById('r-med').textContent      = myStats.risk_medium;
  document.getElementById('r-high').textContent     = myStats.risk_high;

  // Accuracy chart
  const res = await fetch('/api/model_results').then(r=>r.json());
  killChart('accuracyChart');
  const names = Object.keys(res);
  const accs  = names.map(n=>res[n].accuracy);
  const PAL   = ['#6c63ff','#00d4aa','#ff6b6b','#ffd93d','#b464ff'];
  charts['accuracyChart'] = new Chart(document.getElementById('accuracyChart'),{
    type:'bar',
    data:{ labels:names, datasets:[{
      label:'Accuracy %', data:accs,
      backgroundColor:PAL.map(c=>c+'33'), borderColor:PAL, borderWidth:2, borderRadius:8
    }]},
    options:{...CD, plugins:{...CD.plugins, legend:{display:false}},
             scales:{...CD.scales, y:{...CD.scales.y, min:70,max:100}}}
  });

  // Grade distribution from user's students
  const pd = myStats.pred_dist;
  const wrap = document.getElementById('gradeChartWrap');
  const empty = document.getElementById('gradeChartEmpty');
  if (!pd || Object.keys(pd).length === 0) {
    wrap.style.display = 'none'; empty.style.display = 'block';
  } else {
    wrap.style.display = 'block'; empty.style.display = 'none';
    killChart('gradeChart');
    charts['gradeChart'] = new Chart(document.getElementById('gradeChart'),{
      type:'doughnut',
      data:{
        labels:['High','Medium','Low'],
        datasets:[{
          data:[pd['High']||0, pd['Medium']||0, pd['Low']||0],
          backgroundColor:['rgba(0,212,170,.7)','rgba(255,217,61,.7)','rgba(255,107,107,.7)'],
          borderColor:['#00d4aa','#ffd93d','#ff6b6b'], borderWidth:2,
        }]
      },
      options:{...CD, cutout:'60%'}
    });
  }
}

// ── MODELS TAB ────────────────────────────────
async function loadModels() {
  const res  = await fetch('/api/model_results').then(r=>r.json());
  const best = Object.entries(res).sort((a,b)=>b[1].accuracy-a[1].accuracy)[0][0];
  const ICONS= {'Random Forest':'🌲','Decision Tree':'🌿','SVM':'🔷','Neural Network':'🧠','Logistic Regression':'📐'};
  const grid = document.getElementById('modelsGrid');
  grid.innerHTML = '';
  for (const [name,m] of Object.entries(res)) {
    const isBest = name === best;
    grid.innerHTML += `<div class="model-card ${isBest?'best-model':''}">
      <div class="mc-name">${ICONS[name]||'🤖'} ${name}</div>
      ${isBest?'<div class="mc-best">⭐ Best Model</div>':'<div style="margin-bottom:.875rem"></div>'}
      <div>
        ${['accuracy','f1','precision','recall'].map(k=>`
          <div class="mc-metric"><span class="mc-metric-label">${k[0].toUpperCase()+k.slice(1)}</span><span class="mc-metric-val">${m[k]}%</span></div>
          <div class="mc-bar-wrap"><div class="mc-bar" style="width:${m[k]}%;background:${isBest?'#6c63ff':'#3a4059'}"></div></div>
        `).join('')}
      </div>
    </div>`;
  }
  killChart('metricsChart');
  const names = Object.keys(res);
  const MET   = ['accuracy','precision','recall','f1'];
  const MC    = ['#6c63ff','#00d4aa','#ff6b6b','#ffd93d','#b464ff'];
  charts['metricsChart'] = new Chart(document.getElementById('metricsChart'),{
    type:'bar',
    data:{ labels:names, datasets:MET.map((m,i)=>({
      label:m[0].toUpperCase()+m.slice(1),
      data:names.map(n=>res[n][m]),
      backgroundColor:MC[i]+'55', borderColor:MC[i], borderWidth:1.5, borderRadius:4,
    }))},
    options:{...CD, scales:{...CD.scales, y:{...CD.scales.y, min:70,max:100}}}
  });
}

// ── FEATURES TAB ──────────────────────────────
async function loadFeatures() {
  const data = await fetch('/api/feature_importance').then(r=>r.json());
  killChart('featureChart');
  charts['featureChart'] = new Chart(document.getElementById('featureChart'),{
    type:'bar',
    data:{ labels:data.map(d=>d.feature), datasets:[{
      label:'Importance (%)', data:data.map(d=>d.importance),
      backgroundColor:data.map((_,i)=>i===0?'#6c63ff':i===1?'#00d4aa':i===2?'#ffd93d':'#2a3049'),
      borderColor:data.map((_,i)=>i===0?'#6c63ff':i===1?'#00d4aa':i===2?'#ffd93d':'#3a4059'),
      borderWidth:1.5, borderRadius:6,
    }]},
    options:{...CD, indexAxis:'y',
             plugins:{...CD.plugins, legend:{display:false}},
             scales:{x:{...CD.scales.x}, y:{ticks:{color:'#e8eaf6',font:{weight:'600'}},grid:{display:false}}}}
  });
}

// ── PREDICT ───────────────────────────────────
let probChart = null;

async function runPrediction() {
  const btn = document.querySelector('.predict-btn');
  btn.textContent = '⏳ Predicting…'; btn.disabled = true;

  const ids = ['sex','age','address','famsize','Pstatus','Medu','Fedu','Mjob','Fjob',
    'reason','guardian','traveltime','studytime','failures','schoolsup','famsup','paid',
    'activities','nursery','higher','internet','romantic','famrel','freetime','goout',
    'Dalc','Walc','health','absences','G1','G2','school','subject'];

  const payload = {};
  ids.forEach(id => {
    const el = document.getElementById(id);
    if (el) payload[id] = isNaN(el.value) ? el.value : Number(el.value);
  });

  try {
    const data = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}).then(r=>r.json());
    if (!data.success) throw new Error(data.error);
    showResult(data);
  } catch(e) { alert('Prediction failed: '+e.message); }
  finally { btn.textContent='🔮 Predict Performance'; btn.disabled=false; }
}

function showResult(data) {
  document.getElementById('resultPlaceholder').style.display='none';
  document.getElementById('resultContent').style.display='block';
  const pred=data.prediction, risk=data.risk_level;
  const rb=document.getElementById('riskBadge');
  rb.className='risk-badge risk-'+risk;
  rb.textContent={low:'🟢 Low Risk',medium:'🟡 Medium Risk',high:'🔴 High Risk'}[risk];
  const gc=document.getElementById('gradeCircle');
  gc.className='grade-circle '+pred.toLowerCase()+'-grade';
  document.getElementById('gradeLabel').textContent=pred;
  document.getElementById('gradeSub').textContent=pred==='High'?'Outstanding':pred==='Medium'?'Average':'At Risk';
  document.getElementById('g3Est').textContent=data.estimated_g3;
  document.getElementById('modelBreakdown').innerHTML=Object.entries(data.all_models)
    .map(([n,i])=>`<div class="model-row"><span class="model-row-name">${n}</span><span class="model-row-pred pred-${i.label.toLowerCase()}">${i.label}</span></div>`).join('');
  if(probChart){probChart.destroy();}
  const probs=data.all_models[data.best_model].probabilities;
  probChart=new Chart(document.getElementById('probChart'),{
    type:'doughnut',
    data:{ labels:Object.keys(probs), datasets:[{
      data:Object.values(probs),
      backgroundColor:['rgba(0,212,170,.7)','rgba(255,217,61,.7)','rgba(255,107,107,.7)'],
      borderColor:['#00d4aa','#ffd93d','#ff6b6b'],borderWidth:2
    }]},
    options:{plugins:{legend:{position:'bottom',labels:{color:'#7c8299',boxWidth:12}}},cutout:'55%'}
  });
  const advice={High:'✅ Strong academic potential. Continue with enrichment activities and advanced coursework.',
    Medium:'⚠️ Adequate performance — benefits from additional study support and attendance monitoring.',
    Low:'🚨 At risk of poor performance. Immediate intervention recommended — review study habits and connect with a counselor.'};
  const ab=document.getElementById('adviceBox');
  ab.textContent=advice[pred];
  ab.style.borderLeftColor=pred==='High'?'#00d4aa':pred==='Medium'?'#ffd93d':'#ff6b6b';
}

// ── CLASSES ───────────────────────────────────
async function loadClasses() {
  const list = document.getElementById('classesList');
  list.innerHTML='<div style="color:var(--muted);font-size:.85rem;padding:1rem">Loading…</div>';
  const classes = await fetch('/api/classes').then(r=>r.json());
  if (!classes.length) {
    list.innerHTML='<div class="empty-state"><div class="empty-icon">🏫</div><div>No classes yet. Create your first class!</div></div>';
    return;
  }
  list.innerHTML = classes.map(c=>`
    <div class="class-card" onclick="openClass(${c.id},'${escHtml(c.name)}','${escHtml(c.subject)}')">
      <div class="class-card-subject">${escHtml(c.subject)}</div>
      <div class="class-card-name">${escHtml(c.name)}</div>
      <div class="class-card-meta">Created ${fmtDate(c.created)}</div>
      <div class="class-card-footer">
        <span class="class-card-count">👥 ${c.student_count} student${c.student_count!==1?'s':''}</span>
        <span class="class-card-arrow">→</span>
      </div>
    </div>
  `).join('');
}

function openClass(id, name, subject) {
  currentClassId = id;
  document.getElementById('classesList').style.display='none';
  document.querySelector('.classes-header').style.display='none';
  document.getElementById('studentsView').style.display='block';
  document.getElementById('currentClassName').textContent=name;
  document.getElementById('currentClassSubject').textContent=subject;
  loadStudents(id);
}

function closeStudentsView() {
  currentClassId=null;
  document.getElementById('studentsView').style.display='none';
  document.getElementById('classesList').style.display='';
  document.querySelector('.classes-header').style.display='';
  loadClasses();
}

async function deleteCurrentClass() {
  if (!confirm('Delete this class and all its students?')) return;
  await fetch(`/api/classes/${currentClassId}`,{method:'DELETE'});
  closeStudentsView();
}

// ── STUDENTS ──────────────────────────────────
async function loadStudents(cid) {
  const wrap = document.getElementById('studentsTable');
  const sum  = document.getElementById('classSummary');
  wrap.innerHTML='<div style="color:var(--muted);padding:1.5rem;font-size:.85rem">Loading…</div>';

  const students = await fetch(`/api/classes/${cid}/students`).then(r=>r.json());

  // Summary
  const total=students.length;
  const high=students.filter(s=>s.prediction==='High').length;
  const med =students.filter(s=>s.prediction==='Medium').length;
  const low =students.filter(s=>s.prediction==='Low').length;
  const avgG3=total?Math.round(students.reduce((a,s)=>a+(s.predicted_g3||0),0)/total):0;

  sum.innerHTML=`
    <div class="cs-card"><div class="cs-val">${total}</div><div class="cs-label">Total Students</div></div>
    <div class="cs-card" style="border-top:3px solid #00d4aa"><div class="cs-val" style="color:#00d4aa">${high}</div><div class="cs-label">🟢 High</div></div>
    <div class="cs-card" style="border-top:3px solid #ffd93d"><div class="cs-val" style="color:#ffd93d">${med}</div><div class="cs-label">🟡 Medium</div></div>
    <div class="cs-card" style="border-top:3px solid #ff6b6b"><div class="cs-val" style="color:#ff6b6b">${low}</div><div class="cs-label">🔴 Low</div></div>
  `;

  if (!total) {
    wrap.innerHTML='<div class="empty-state"><div class="empty-icon">👥</div><div>No students yet. Add your first student!</div></div>';
    return;
  }

  wrap.innerHTML=`<table>
    <thead><tr>
      <th>Name</th><th>G1</th><th>G2</th><th>Pred. G3</th><th>Performance</th><th>Risk</th><th>Actions</th>
    </tr></thead>
    <tbody>${students.map(s=>{
      const f=s.features||{};
      return `<tr>
        <td><strong>${escHtml(s.name)}</strong></td>
        <td>${f.G1??'—'}</td>
        <td>${f.G2??'—'}</td>
        <td><span class="g3-pill">${s.predicted_g3??'—'}/20</span></td>
        <td><span class="pred-badge ${(s.prediction||'').toLowerCase()}">${s.prediction||'—'}</span></td>
        <td>${riskIcon(s.risk_level)}</td>
        <td><div class="tbl-actions">
          <button class="tbl-btn" onclick="openEditStudent(${s.id})">✏️ Edit</button>
          <button class="tbl-btn" onclick="repredictStudent(${s.id},this)">🔄</button>
          <button class="tbl-btn del" onclick="deleteStudent(${s.id})">🗑</button>
        </div></td>
      </tr>`;
    }).join('')}</tbody>
  </table>`;
}

function riskIcon(r){ return r==='low'?'🟢 Low':r==='medium'?'🟡 Medium':'🔴 High'; }

async function repredictStudent(sid, btn) {
  btn.textContent='⏳'; btn.disabled=true;
  await fetch(`/api/students/${sid}/repredict`,{method:'POST'});
  loadStudents(currentClassId);
}

async function deleteStudent(sid) {
  if (!confirm('Remove this student?')) return;
  await fetch(`/api/students/${sid}`,{method:'DELETE'});
  loadStudents(currentClassId);
  loadDashboard();
}

// ── MODALS ────────────────────────────────────
function openModal(id)  { document.getElementById(id).style.display='flex'; }
function closeModal(id) { document.getElementById(id).style.display='none'; }

// Class modal
function openClassModal(clsId=null) {
  editingClassId=clsId;
  document.getElementById('classModalTitle').textContent = clsId?'Edit Class':'New Class';
  document.getElementById('classModalBtn').textContent   = clsId?'Save Changes':'Create Class';
  document.getElementById('className').value='';
  document.getElementById('classError').style.display='none';
  openModal('classModal');
}

async function saveClass() {
  const name    = document.getElementById('className').value.trim();
  const subject = document.getElementById('classSubject').value;
  const errEl   = document.getElementById('classError');
  errEl.style.display='none';
  if (!name) { errEl.textContent='Class name is required.'; errEl.style.display='block'; return; }
  const btn = document.getElementById('classModalBtn');
  btn.disabled=true;

  const url    = editingClassId?`/api/classes/${editingClassId}`:'/api/classes';
  const method = editingClassId?'PUT':'POST';
  const res    = await fetch(url,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify({name,subject})});
  const data   = await res.json();

  btn.disabled=false;
  if (data.error) { errEl.textContent=data.error; errEl.style.display='block'; return; }
  closeModal('classModal');
  loadClasses();
  loadDashboard();
}

// Student modal
function openAddStudentModal() {
  editingStudentId=null;
  document.getElementById('studentModalTitle').textContent='Add Student';
  document.getElementById('studentModalBtn').textContent='Add Student';
  document.getElementById('studentError').style.display='none';
  // Reset fields
  document.getElementById('sName').value='';
  document.getElementById('sG1').value=12;
  document.getElementById('sG2').value=13;
  document.getElementById('sSex').value='M';
  document.getElementById('sAge').value=17;
  document.getElementById('sAddress').value='U';
  document.getElementById('sStudytime').value=2;
  document.getElementById('sFailures').value=0;
  document.getElementById('sAbsences').value=3;
  document.getElementById('sMedu').value=2;
  document.getElementById('sFedu').value=2;
  document.getElementById('sDalc').value=1;
  document.getElementById('sWalc').value=1;
  document.getElementById('sHealth').value=3;
  document.getElementById('sFamrel').value=4;
  document.getElementById('sHigher').value='yes';
  document.getElementById('sInternet').value='yes';
  document.getElementById('sSchoolsup').value='no';
  document.getElementById('sFamsize').value='GT3';
  document.getElementById('sSchool').value='GP';
  document.getElementById('sSubject').value='Math';
  openModal('studentModal');
}

async function openEditStudent(sid) {
  const res = await fetch(`/api/classes/${currentClassId}/students`).then(r=>r.json());
  const s   = res.find(x=>x.id===sid);
  if (!s) return;
  editingStudentId=sid;
  const f=s.features||{};
  document.getElementById('studentModalTitle').textContent='Edit Student';
  document.getElementById('studentModalBtn').textContent='Save Changes';
  document.getElementById('studentError').style.display='none';
  document.getElementById('sName').value=s.name;
  document.getElementById('sG1').value=f.G1??12;
  document.getElementById('sG2').value=f.G2??13;
  document.getElementById('sSex').value=f.sex||'M';
  document.getElementById('sAge').value=f.age||17;
  document.getElementById('sAddress').value=f.address||'U';
  document.getElementById('sStudytime').value=f.studytime||2;
  document.getElementById('sFailures').value=f.failures||0;
  document.getElementById('sAbsences').value=f.absences||3;
  document.getElementById('sMedu').value=f.Medu??2;
  document.getElementById('sFedu').value=f.Fedu??2;
  document.getElementById('sDalc').value=f.Dalc||1;
  document.getElementById('sWalc').value=f.Walc||1;
  document.getElementById('sHealth').value=f.health||3;
  document.getElementById('sFamrel').value=f.famrel||4;
  document.getElementById('sHigher').value=f.higher||'yes';
  document.getElementById('sInternet').value=f.internet||'yes';
  document.getElementById('sSchoolsup').value=f.schoolsup||'no';
  document.getElementById('sFamsize').value=f.famsize||'GT3';
  document.getElementById('sSchool').value=f.school||'GP';
  document.getElementById('sSubject').value=f.subject||'Math';
  openModal('studentModal');
}

async function saveStudent() {
  const name = document.getElementById('sName').value.trim();
  const errEl= document.getElementById('studentError');
  errEl.style.display='none';
  if (!name) { errEl.textContent='Student name is required.'; errEl.style.display='block'; return; }

  const payload = {
    name,
    G1:       +document.getElementById('sG1').value,
    G2:       +document.getElementById('sG2').value,
    sex:       document.getElementById('sSex').value,
    age:      +document.getElementById('sAge').value,
    address:   document.getElementById('sAddress').value,
    studytime:+document.getElementById('sStudytime').value,
    failures: +document.getElementById('sFailures').value,
    absences: +document.getElementById('sAbsences').value,
    Medu:     +document.getElementById('sMedu').value,
    Fedu:     +document.getElementById('sFedu').value,
    Dalc:     +document.getElementById('sDalc').value,
    Walc:     +document.getElementById('sWalc').value,
    health:   +document.getElementById('sHealth').value,
    famrel:   +document.getElementById('sFamrel').value,
    higher:    document.getElementById('sHigher').value,
    internet:  document.getElementById('sInternet').value,
    schoolsup: document.getElementById('sSchoolsup').value,
    famsize:   document.getElementById('sFamsize').value,
    school:    document.getElementById('sSchool').value,
    subject:   document.getElementById('sSubject').value,
    // defaults
    Pstatus:'T', Mjob:'other', Fjob:'other', reason:'course', guardian:'mother',
    famsup:'yes', paid:'no', activities:'no', nursery:'yes', romantic:'no',
    traveltime:1, freetime:3, goout:3,
  };

  const btn = document.getElementById('studentModalBtn');
  btn.disabled=true; btn.textContent='Saving…';

  const url    = editingStudentId ? `/api/students/${editingStudentId}` : `/api/classes/${currentClassId}/students`;
  const method = editingStudentId ? 'PUT' : 'POST';
  const res    = await fetch(url,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data   = await res.json();

  btn.disabled=false; btn.textContent=editingStudentId?'Save Changes':'Add Student';
  if (data.error) { errEl.textContent=data.error; errEl.style.display='block'; return; }
  closeModal('studentModal');
  loadStudents(currentClassId);
  loadDashboard();
}

// ── UTILS ─────────────────────────────────────
function escHtml(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
function fmtDate(iso){ try{ return new Date(iso).toLocaleDateString('en-IN',{day:'numeric',month:'short',year:'numeric'}); }catch{ return iso||''; } }

// Close modal on overlay click
document.querySelectorAll('.modal-overlay').forEach(el=>{
  el.addEventListener('click',e=>{ if(e.target===el) el.style.display='none'; });
});

// ── BOOT ──────────────────────────────────────
(async function init() {
  await loadUser();
  await loadDashboard();
  // pre-load classes list when that tab is activated
  document.querySelector('[onclick*="classes"]').addEventListener('click',()=>{ setTimeout(loadClasses,50); });
})();