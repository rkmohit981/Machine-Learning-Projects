(function(){

  /* ---------------- API config ---------------- */
  const API_URL = 'http://127.0.0.1:8000/predict';

  /* ---------------- Countries datalist ---------------- */
  const COUNTRIES = ["United States","India","United Kingdom","Canada","Australia","Germany","France","Brazil","Mexico","Japan","South Korea","China","Nigeria","South Africa","Philippines","Indonesia","Pakistan","Bangladesh","Vietnam","Italy","Spain","Netherlands","Sweden","Norway","Turkey","Egypt","Kenya","Argentina","Colombia","Poland","Ireland","New Zealand","Singapore","UAE","Saudi Arabia","Russia","Ukraine","Thailand","Malaysia"];
  const dl = document.getElementById('countryList');
  COUNTRIES.forEach(c => { const o=document.createElement('option'); o.value=c; dl.appendChild(o); });

  /* ---------------- state ---------------- */
  const state = {
    Age: null, Gender: null, Country: '', Academic_Level: null,
    Most_Used_Platform: '', Purpose_Of_Use: null,
    Avg_Daily_Usage_Hours: 3, Daily_Unlocks: null, Study_Hours: 2,
    Physical_Activity_Hours: 1, Sleep_Hours_Per_Night: 7, Stress_Level: null
  };

  /* ---------------- segmented controls ---------------- */
  document.querySelectorAll('.segmented').forEach(group=>{
    const key = group.dataset.group;
    group.querySelectorAll('button').forEach(btn=>{
      btn.addEventListener('click', ()=>{
        group.querySelectorAll('button').forEach(b=>b.classList.remove('active'));
        btn.classList.add('active');
        state[key] = btn.dataset.value;
        if(key === 'Stress_Level') updateOrbMood();
      });
    });
  });

  /* ---------------- plain + range inputs ---------------- */
  function bindNumber(id, isFloat){
    const el = document.getElementById(id);
    el.addEventListener('input', ()=>{
      state[id] = el.value === '' ? null : (isFloat ? parseFloat(el.value) : parseInt(el.value,10));
      const badge = document.getElementById(id+'Val');
      if(badge) badge.textContent = el.value === '' ? '—' : el.value;
      if(id === 'Avg_Daily_Usage_Hours' || id === 'Sleep_Hours_Per_Night') updateOrbMood();
    });
  }
  ['Age'].forEach(id=>bindNumber(id,false));
  ['Daily_Unlocks'].forEach(id=>bindNumber(id,false));
  ['Avg_Daily_Usage_Hours','Study_Hours','Physical_Activity_Hours','Sleep_Hours_Per_Night'].forEach(id=>bindNumber(id,true));

  document.getElementById('Country').addEventListener('input', e=> state.Country = e.target.value);
  document.getElementById('Most_Used_Platform').addEventListener('change', e=> state.Most_Used_Platform = e.target.value);

  /* ---------------- Aura mood response ---------------- */
  const orbCore = document.getElementById('auraCore');
  function updateOrbMood(){
    let tone = 0.5; // 0 calm/mint -> 1 alert/coral
    const stressMap = {Low:0.1, Medium:0.4, High:0.72, 'Very High':0.95};
    if(state.Stress_Level) tone = stressMap[state.Stress_Level];
    if(state.Avg_Daily_Usage_Hours > 8) tone = Math.min(1, tone + 0.15);
    if(state.Sleep_Hours_Per_Night < 5) tone = Math.min(1, tone + 0.15);

    const speed = (7 - tone*4).toFixed(2);
    orbCore.style.animationDuration = `${14 - tone*8}s, ${9 - tone*4}s`;
    document.getElementById('auraOrb').style.animationDuration = `${6.5 - tone*3}s`;

    const calmA = [155,140,255], calmB=[94,234,212];
    const hotA = [255,155,113], hotB=[255,107,157];
    const mix = (a,b,t)=>a.map((v,i)=>Math.round(v+(b[i]-v)*t));
    const c1 = mix(calmA, hotA, tone);
    const c2 = mix(calmB, hotB, tone);
    orbCore.style.background = `radial-gradient(circle at 32% 28%, rgba(255,255,255,0.9), transparent 32%), conic-gradient(from 200deg, rgb(${c1}), rgb(${c2}) 35%, rgb(${hotA}) ${68+tone*10}%, rgb(${c1}))`;
  }

  /* ---------------- canvas particle field (parallax depth) ---------------- */
  const canvas = document.getElementById('auraCanvas');
  const ctx = canvas.getContext('2d');
  let particles = [], W=0, H=0, mouseX=0, mouseY=0;

  function resizeCanvas(){
    const rect = canvas.getBoundingClientRect();
    W = canvas.width = rect.width * devicePixelRatio;
    H = canvas.height = rect.height * devicePixelRatio;
  }
  function initParticles(){
    particles = Array.from({length: 46}, ()=>({
      x: Math.random()*W, y: Math.random()*H,
      r: (Math.random()*1.6+0.4)*devicePixelRatio,
      depth: Math.random()*0.8+0.2,
      a: Math.random()*Math.PI*2,
      speed: Math.random()*0.004+0.001
    }));
  }
  function drawParticles(t){
    ctx.clearRect(0,0,W,H);
    const cx = W/2 + mouseX*14, cy = H/2 + mouseY*14;
    particles.forEach(p=>{
      p.a += p.speed;
      const orbitR = Math.min(W,H)*0.42*p.depth;
      const x = cx + Math.cos(p.a)*orbitR + mouseX*20*p.depth;
      const y = cy + Math.sin(p.a)*orbitR*0.9 + mouseY*20*p.depth;
      const alpha = 0.15 + p.depth*0.45;
      ctx.beginPath();
      ctx.arc(x,y,p.r*(0.7+p.depth), 0, Math.PI*2);
      ctx.fillStyle = `rgba(245,243,255,${alpha})`;
      ctx.fill();
    });
    requestAnimationFrame(drawParticles);
  }
  window.addEventListener('resize', ()=>{ resizeCanvas(); initParticles(); });
  document.addEventListener('mousemove', e=>{
    mouseX = (e.clientX / window.innerWidth - 0.5);
    mouseY = (e.clientY / window.innerHeight - 0.5);
    const panel = document.getElementById('panel');
    const rect = panel.getBoundingClientRect();
    const inside = e.clientX>rect.left && e.clientX<rect.right && e.clientY>rect.top && e.clientY<rect.bottom;
    if(inside){
      const px = (e.clientX - rect.left)/rect.width - 0.5;
      const py = (e.clientY - rect.top)/rect.height - 0.5;
      panel.style.transform = `rotateY(${px*3.5}deg) rotateX(${-py*3.5}deg)`;
    } else {
      panel.style.transform = `rotateY(0deg) rotateX(0deg)`;
    }
  });
  resizeCanvas(); initParticles(); requestAnimationFrame(drawParticles); updateOrbMood();

  /* ---------------- scroll reveal ---------------- */
  const io = new IntersectionObserver((entries)=>{
    entries.forEach(en=>{ if(en.isIntersecting){ en.target.style.animationPlayState='running'; io.unobserve(en.target); } });
  }, {threshold:.1});
  document.querySelectorAll('.field').forEach(f=> io.observe(f));

  /* ---------------- validation + submit ---------------- */
  const form = document.getElementById('predictForm');
  const submitBtn = document.getElementById('submitBtn');
  const errorBanner = document.getElementById('errorBanner');

  function showError(msg){
    errorBanner.textContent = msg;
    errorBanner.classList.add('show');
  }
  function clearError(){
    errorBanner.classList.remove('show'); errorBanner.textContent='';
  }

  function validate(){
    const required = ['Age','Gender','Country','Academic_Level','Most_Used_Platform','Purpose_Of_Use','Daily_Unlocks','Stress_Level'];
    for(const key of required){
      const v = state[key];
      if(v === null || v === '' || Number.isNaN(v)) return `Please fill in "${key.replace(/_/g,' ')}" before continuing.`;
    }
    if(state.Age < 10 || state.Age > 100) return 'Age should be between 10 and 100.';
    if(state.Daily_Unlocks < 0) return 'Daily unlocks can\'t be negative.';
    return null;
  }

  form.addEventListener('submit', async (e)=>{
    e.preventDefault();
    clearError();
    const problem = validate();
    if(problem){ showError(problem); return; }

    submitBtn.classList.add('loading');
    submitBtn.disabled = true;

    const payload = {
      Age: state.Age,
      Gender: state.Gender,
      Country: state.Country,
      Academic_Level: state.Academic_Level,
      Most_Used_Platform: state.Most_Used_Platform,
      Purpose_Of_Use: state.Purpose_Of_Use,
      Avg_Daily_Usage_Hours: state.Avg_Daily_Usage_Hours,
      Daily_Unlocks: state.Daily_Unlocks,
      Study_Hours: state.Study_Hours,
      Physical_Activity_Hours: state.Physical_Activity_Hours,
      Sleep_Hours_Per_Night: state.Sleep_Hours_Per_Night,
      Stress_Level: state.Stress_Level
    };

    try{
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if(!res.ok){
        let detail = `Server responded with ${res.status}.`;
        try{ const j = await res.json(); if(j.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); }catch(_){}
        throw new Error(detail);
      }

      const data = await res.json();
      showResult(data.predicted_mental_health_score);

    }catch(err){
      const msg = (err instanceof TypeError)
        ? 'Could not reach the API. Make sure uvicorn is running at http://127.0.0.1:8000 and CORS is enabled.'
        : err.message;
      showError(msg);
    }finally{
      submitBtn.classList.remove('loading');
      submitBtn.disabled = false;
    }
  });

  /* ---------------- result overlay ---------------- */
  const overlay = document.getElementById('overlay');
  const gaugeFill = document.getElementById('gaugeFill');
  const scoreValue = document.getElementById('scoreValue');
  const resultBand = document.getElementById('resultBand');
  const resultCopy = document.getElementById('resultCopy');
  const CIRC = 2 * Math.PI * 52;
  gaugeFill.style.strokeDasharray = `0 ${CIRC}`;

  function bandFor(score){
    if(score >= 7.5) return {label:'Thriving', color:'#5eead4', copy:'Your inputs point to a healthy balance between screen time, rest, and activity. Keep an eye on what\'s working for you.'};
    if(score >= 5.5) return {label:'Steady', color:'#9b8cff', copy:'A reasonably balanced picture, with some room to tighten sleep or screen habits if you want more headroom.'};
    if(score >= 3.5) return {label:'Under strain', color:'#ff9b71', copy:'A few of your inputs — usage, sleep, or stress — are pulling the reading down. Small adjustments there could help.'};
    return {label:'Struggling', color:'#ff6b9d', copy:'This combination of habits often correlates with real strain. Consider talking to someone you trust or a professional.'};
  }

  function showResult(rawScore){
    const score = Math.max(0, Math.min(10, rawScore));
    const band = bandFor(score);
    resultBand.textContent = band.label;
    resultBand.style.color = band.color;
    resultCopy.textContent = band.copy;
    gaugeFill.setAttribute('stroke', band.color);
    scoreValue.textContent = rawScore.toFixed(2);
    scoreValue.style.color = band.color;

    overlay.classList.add('show');

    // animate gauge + count-up
    requestAnimationFrame(()=>{
      const frac = score/10;
      gaugeFill.style.strokeDasharray = `${frac*CIRC} ${CIRC}`;
    });
    let start=null; const from=0, to=rawScore, dur=900;
    function step(ts){
      if(!start) start=ts;
      const p = Math.min(1,(ts-start)/dur);
      const eased = 1-Math.pow(1-p,3);
      scoreValue.textContent = (from + (to-from)*eased).toFixed(2);
      if(p<1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);

    // sync orb to result mood permanently until user edits again
    const t = 1 - score/10;
    orbCore.style.background = `radial-gradient(circle at 32% 28%, rgba(255,255,255,0.9), transparent 32%), conic-gradient(from 200deg, ${band.color}, var(--accent-mint) 35%, ${band.color} 68%, ${band.color})`;
  }

  function closeOverlay(){ overlay.classList.remove('show'); }
  document.getElementById('closeResult').addEventListener('click', closeOverlay);
  document.getElementById('closeResult2').addEventListener('click', closeOverlay);
  document.getElementById('tryAgainBtn').addEventListener('click', closeOverlay);
  overlay.addEventListener('click', (e)=>{ if(e.target === overlay) closeOverlay(); });
  document.addEventListener('keydown', e=>{ if(e.key==='Escape') closeOverlay(); });

})();
