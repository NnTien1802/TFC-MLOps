/* TF-C V3: frontend-only visualization. Prediction values always come from POST /predict. */
(() => {
  'use strict';
  const N = 206;
  const K = 8;
  const MAX_SAFE_ABS = 1e6; // Client guard for a known extreme-input failure; backend validation is still required.
  const $ = (id) => document.getElementById(id);
  const state = {
    mode: 'sample',
    sampleName: 'wave',
    samples: null,
    sourceName: 'synthetic:wave',
    prediction: null,
    durationMs: null,
    checking: false,
    isPredicting: false
  };

  function noise(i, seed = 1) {
    const v = Math.sin((i + 1) * 12.9898 + seed * 78.233) * 43758.5453;
    return (v - Math.floor(v)) * 2 - 1;
  }
  function makeSynthetic(type) {
    return Array.from({length:N}, (_,i) => {
      const t = i / (N - 1);
      if (type === 'pulse') {
        return 0.12 * Math.sin(t*23) + 0.9*Math.exp(-Math.pow((t-.2)/.065,2))
          -0.65*Math.exp(-Math.pow((t-.44)/.035,2)) + 1.05*Math.exp(-Math.pow((t-.75)/.06,2)) + noise(i,2)*.06;
      }
      if (type === 'mix') {
        return .57*Math.sin(2*Math.PI*5*t) + .26*Math.sin(2*Math.PI*13*t+.2)
          + .18*Math.sin(2*Math.PI*29*t+1.2) + noise(i,3)*.06;
      }
      return .42*Math.sin(2*Math.PI*3.5*t) + .21*Math.sin(2*Math.PI*12*t)
        + .08*Math.cos(2*Math.PI*31*t) + noise(i,1)*.07;
    }).map(x=>Number(x.toFixed(6)));
  }

  function validate(values) {
    if (!Array.isArray(values)) throw new Error('Dữ liệu phải là danh sách các số.');
    if (values.length !== N) {
      const extra = values.length === 618 ? ' Có vẻ đây là 3 kênh × 206; API V3 chỉ nhận 1 kênh đã tiền xử lý.' : '';
      throw new Error(`Cần đúng ${N} giá trị; hiện có ${values.length}.${extra}`);
    }
    const numbers = values.map((v,i) => {
      if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`Giá trị thứ ${i+1} không phải số hữu hạn.`);
      if (Math.abs(v) > MAX_SAFE_ABS) throw new Error(`Giá trị thứ ${i+1} vượt giới hạn kiểm tra frontend ±${MAX_SAFE_ABS.toLocaleString('en-US')}.`);
      return v;
    });
    return numbers;
  }
  function parseFileContent(content, fileName) {
    const text = content.replace(/^\uFEFF/, '').trim();
    if (!text) throw new Error('Tệp trống.');
    const extension = fileName.toLowerCase().split('.').pop();
    if (extension === 'json' || text.startsWith('{') || text.startsWith('[')) {
      let parsed;
      try { parsed = JSON.parse(text); } catch { throw new Error('Tệp JSON không hợp lệ.'); }
      if (parsed && !Array.isArray(parsed) && Object.prototype.hasOwnProperty.call(parsed,'samples')) parsed = parsed.samples;
      if (!Array.isArray(parsed) || parsed.some(x=>Array.isArray(x))) throw new Error('JSON cần chứa 206 số một chiều, hoặc đối tượng {"samples":[...]}.');
      return validate(parsed);
    }
    let lines = text.split(/\r?\n/).map(line=>line.trim()).filter(Boolean);
    const first = lines[0].replace(/[",;\s]/g,'');
    if (/^(value|sample|samples|signal)$/i.test(first)) lines = lines.slice(1);
    const tokens = lines.join(' ').split(/[,;\s]+/).filter(Boolean);
    const values = tokens.map((token,i)=>{
      const n = Number(token);
      if (token === '' || !Number.isFinite(n)) throw new Error(`Giá trị CSV/TXT thứ ${i+1} không phải số: ${token.slice(0,20)}`);
      return n;
    });
    return validate(values);
  }

  function setMessage(kind, title, detail) {
    const el = $('run-message');
    el.className = 'run-message' + (kind ? ` ${kind}` : '');
    el.querySelector('strong').textContent = title;
    el.querySelector('span:not(.ring-icon)').textContent = detail;
  }
  function setModelBadge(ok, message) {
    const badge = $('model-status-badge');
    badge.className = 'status-badge' + (ok===true?' online':ok===false?' offline':'');
    $('model-status-text').textContent = message;
  }
  function getCanvasCtx(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width*pixelRatio);
    canvas.height = Math.round(rect.height*pixelRatio);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(pixelRatio,0,0,pixelRatio,0,0);
    return {ctx,w:rect.width,h:rect.height};
  }
  function drawGrid(ctx,w,h,margins) {
    ctx.strokeStyle='#eef0f5';ctx.lineWidth=1;
    for(let k=0;k<5;k++) {
      const y=margins.top+(h-margins.top-margins.bottom)*k/4;
      ctx.beginPath();ctx.moveTo(margins.left,y);ctx.lineTo(w-margins.right,y);ctx.stroke();
    }
    for(let k=0;k<5;k++) {
      const x=margins.left+(w-margins.left-margins.right)*k/4;
      ctx.beginPath();ctx.moveTo(x,margins.top);ctx.lineTo(x,h-margins.bottom);ctx.stroke();
    }
  }
  function drawTime(canvas,values,mini=false) {
    const space=getCanvasCtx(canvas);if (!space) return;
    const {ctx,w,h}=space; ctx.clearRect(0,0,w,h);
    const m=mini?{left:3,right:3,top:8,bottom:8}:{left:22,right:9,top:12,bottom:9};
    if(!mini) drawGrid(ctx,w,h,m);
    if (!values) {
      ctx.strokeStyle='#d6d9e5';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(m.left,h/2);ctx.lineTo(w-m.right,h/2);ctx.stroke();return;
    }
    const minimum=Math.min(...values),maximum=Math.max(...values),delta=Math.max((maximum-minimum)*.16,.1),lo=minimum-delta,hi=maximum+delta;
    const x=(i)=>m.left+i*(w-m.left-m.right)/(N-1);
    const y=(v)=>m.top+(hi-v)*(h-m.top-m.bottom)/(hi-lo);
    const trace=()=>{ctx.beginPath();values.forEach((v,i)=>{if(i===0)ctx.moveTo(x(i),y(v));else ctx.lineTo(x(i),y(v))});};
    if(!mini){trace();ctx.lineTo(x(N-1),h-m.bottom);ctx.lineTo(x(0),h-m.bottom);ctx.closePath();const fill=ctx.createLinearGradient(0,m.top,0,h);fill.addColorStop(0,'rgba(109,94,235,0.16)');fill.addColorStop(1,'rgba(109,94,235,0.005)');ctx.fillStyle=fill;ctx.fill();}
    trace();ctx.strokeStyle='#695de5';ctx.lineWidth=mini?1.5:1.7;ctx.lineJoin='round';ctx.lineCap='round';ctx.stroke();
    if(!mini){ctx.fillStyle='#a4adba';ctx.font='9px Segoe UI, sans-serif';ctx.textAlign='left';ctx.fillText(hi.toFixed(2),1,m.top+4);ctx.fillText('0',1,y(0));ctx.fillText(lo.toFixed(2),1,h-m.bottom);}
  }
  function fftMagnitude(values) {
    const result=[];
    for(let k=0;k<=N/2;k++){
      let real=0,imag=0;
      for(let n=0;n<N;n++){
        const angle=-2*Math.PI*k*n/N;
        real+=values[n]*Math.cos(angle);
        imag+=values[n]*Math.sin(angle);
      }
      result.push(Math.hypot(real,imag)/N);
    }
    return result;
  }
  function drawFrequency(canvas,values) {
    const space=getCanvasCtx(canvas);if(!space)return;
    const {ctx,w,h}=space;ctx.clearRect(0,0,w,h);
    const m={left:22,right:9,top:13,bottom:7};drawGrid(ctx,w,h,m);
    if(!values)return;
    const mag=fftMagnitude(values);
    const top=Math.max(...mag,1e-8);
    const chartH=h-m.top-m.bottom;
    const gap=(w-m.left-m.right)/mag.length;
    ctx.fillStyle='#8b7cf1';
    mag.forEach((v,i)=>{
      const bh=Math.max(0.6,v/top*chartH*0.93);
      const x=m.left+i*gap+0.4;
      ctx.fillRect(x,h-m.bottom-bh,Math.max(.7,gap-0.8),bh);
    });
    ctx.fillStyle='#a4adba';ctx.font='9px Segoe UI, sans-serif';ctx.fillText(top.toFixed(2),1,m.top+4);
  }
  function updatePreview() {
    const v=state.samples;
    $('stat-count').textContent=v?v.length:'0';
    $('vector-badge').textContent=v?`${v.length} / ${N} giá trị`:`0 / ${N} giá trị`;
    const metrics = !v?null:{
      mean:v.reduce((a,b)=>a+b,0)/N,
      rms:Math.sqrt(v.reduce((a,b)=>a+b*b,0)/N),
      peak:Math.max(...v.map(Math.abs))
    };
    $('std-value').textContent=metrics?Math.sqrt(v.reduce((a,b)=>a+(b-metrics.mean)**2,0)/N).toFixed(3):'—';
    $('peak-value').textContent=metrics?metrics.peak.toFixed(3):'—';
    $('rms-value').textContent=metrics?metrics.rms.toFixed(3):'—';
    drawTime($('time-chart'),v);
    drawTime($('mini-chart'),state.mode==='sample'?v:null,true);
    drawFrequency($('freq-chart'),v);
  }
  function resetPrediction() {
    state.prediction=null;state.durationMs=null;
    $('prediction-display').textContent='Chưa dự đoán';
    $('prediction-desc').textContent='Nhấn Run TF-C Prediction để nhận kết quả từ backend.';
    $('top-score-text').textContent='—';$('confidence-fill').style.width='0%';
    $('score-note').textContent='Điểm Softmax được trả về bởi classifier 8 lớp.';
    $('class-bars').replaceChildren();
    const placeholder=document.createElement('div');placeholder.className='scores-placeholder';
    placeholder.innerHTML='<svg viewBox="0 0 24 24" fill="none"><path d="M5 19V9m5 10V5m5 14v-7m5 7V3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg><span>Điểm của 8 lớp sẽ xuất hiện tại đây sau khi chạy TF-C.</span>';
    $('class-bars').appendChild(placeholder);
    $('export-button').disabled=true;
    setMessage('','Sẵn sàng phân tích','Chọn dữ liệu và bắt đầu chạy dự đoán.');
  }
  function switchMode(mode) {
    state.mode=mode;
    const sample=mode==='sample';
    $('sample-section').hidden=!sample;$('file-section').hidden=sample;
    $('mode-sample').classList.toggle('is-active',sample);$('mode-file').classList.toggle('is-active',!sample);
    $('mode-sample').setAttribute('aria-pressed',String(sample));$('mode-file').setAttribute('aria-pressed',String(!sample));
    if(sample){state.samples=makeSynthetic(state.sampleName);state.sourceName=`synthetic:${state.sampleName}`;}
    else{state.samples=null;state.sourceName='';$('file-input').value='';$('file-feedback').textContent='Chưa có tệp nào được chọn.';$('file-feedback').className='file-feedback';}
    resetPrediction();updatePreview();
  }
  async function handleFile(file) {
    if(!file) return;
    state.samples=null;state.sourceName='';resetPrediction();updatePreview();
    try {
      if(file.size>2_000_000)throw new Error('Tệp vượt 2 MB. Mô hình chỉ cần một vector 206 số.');
      const values=parseFileContent(await file.text(),file.name);
      state.samples=values;state.sourceName=`file:${file.name}`;
      $('file-feedback').textContent=`Đã nạp ${file.name} · ${values.length} số hợp lệ.`;
      $('file-feedback').className='file-feedback success';
      setMessage('ok','Dữ liệu hợp lệ','Có thể gửi vector 206 số tới API V3.');
      updatePreview();
    }catch(err){$('file-feedback').textContent=err.message;$('file-feedback').className='file-feedback error';setMessage('error','Dữ liệu chưa hợp lệ',err.message);}
  }
  function renderPrediction(prediction,durationMs) {
    const classId=prediction.class_id;
    const probs=prediction.probabilities;
    const score=probs[classId];
    $('prediction-display').textContent=`Lớp ${classId}`;
    $('prediction-desc').textContent=(state.mode==='sample'?'Mẫu tổng hợp: kết quả chỉ để kiểm tra luồng API, không đánh giá độ chính xác.':'Kết quả suy luận từ checkpoint V3; cần mapping nhãn để hiển thị tên Gesture.');
    $('top-score-text').textContent=`${(score*100).toFixed(2)}%`;
    $('confidence-fill').style.width=`${Math.min(100,Math.max(0,score*100))}%`;
    $('score-note').textContent='Softmax không phải xác suất chắc chắn mô hình dự đoán đúng.';
    const bars=$('class-bars');bars.replaceChildren();
    probs.forEach((v,index)=>{
      const row=document.createElement('div');row.className='score-row'+(index===classId?' predicted':'');
      const label=document.createElement('span');label.className='score-label';label.textContent=`Lớp ${index}`;
      const track=document.createElement('div');track.className='score-track';
      const fill=document.createElement('div');fill.className='score-fill';fill.style.width=`${Math.max(0,Math.min(100,v*100))}%`;track.appendChild(fill);
      const value=document.createElement('span');value.className='score-value';value.textContent=`${(v*100).toFixed(2)}%`;
      row.append(label,track,value);bars.appendChild(row);
    });
    $('export-button').disabled=false;
    const actual=$('true-label').value;
    const evaluation=actual===''?'':Number(actual)===classId?' · Khớp nhãn nhập':' · Khác nhãn nhập';
    setMessage('ok','Dự đoán từ API thành công',`HTTP 200 · ${durationMs.toFixed(0)} ms phản hồi${evaluation}.`);
  }
  async function requestJson(url,options={}) {
    const controller=new AbortController();
    const timer=setTimeout(()=>controller.abort(),10000);
    try {
      const response=await fetch(url,{...options,signal:controller.signal,cache:'no-store'});
      const text=await response.text();
      let data;
      try{data=JSON.parse(text)}catch{throw new Error(`API trả về nội dung không phải JSON (HTTP ${response.status}).`)}
      if(!response.ok){
        const detail=(typeof data?.detail==='string')?data.detail:`HTTP ${response.status}`;
        throw new Error(`API lỗi ${response.status}: ${detail}`);
      }
      return data;
    }catch(err){if(err.name==='AbortError')throw new Error('API không phản hồi trong 10 giây.');throw err;}
    finally{clearTimeout(timer)}
  }
  async function checkBackend() {
    if(state.checking)return;
    state.checking=true;
    setModelBadge(null,'Đang kiểm tra API…');
    try{
      const [health,info]=await Promise.all([requestJson('/health'),requestJson('/model-info')]);
      if(health.model_loaded!==true || info.num_classes!==K || info.input_length!==N){
        setModelBadge(false,'API chưa sẵn sàng suy luận');
        setMessage('error','Chưa có inference V3','Hãy chạy Docker API /predict của V3; Render status API chưa hỗ trợ suy luận.');
      }else{setModelBadge(true,'TF-C model ready');}
    }catch(err){
      setModelBadge(false,'Không kết nối API');
      if(location.protocol==='file:')setMessage('error','Đang xem bản offline','Hãy mở giao diện tại /ui/ của FastAPI để sử dụng API thật.');
      else setMessage('error','Không kết nối Backend',err.message);
    }finally{state.checking=false}
  }
  async function predict() {
    if(state.isPredicting)return;
    if(!state.samples){setMessage('error','Thiếu dữ liệu','Vui lòng tải tệp gồm đúng 206 giá trị đã tiền xử lý.');return;}
    let payload;
    try{payload={samples:validate(state.samples)};}catch(err){setMessage('error','Dữ liệu không hợp lệ',err.message);return;}
    state.isPredicting=true;
    const button=$('predict-button');button.disabled=true;button.querySelector('span').textContent='Đang dự đoán…';
    setMessage('','Đang gọi TF-C','Đợi kết quả tính toán từ POST /predict.');
    const start=performance.now();
    try{
      const result=await requestJson('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      if(!Number.isInteger(result.class_id) || result.class_id<0 || result.class_id>=K || !Array.isArray(result.probabilities) || result.probabilities.length!==K || result.probabilities.some(v=>typeof v!=='number'||!Number.isFinite(v)||v<0||v>1)) throw new Error('Phản hồi API có schema không hợp lệ.');
      const sum=result.probabilities.reduce((a,b)=>a+b,0);
      if(Math.abs(sum-1)>.02)throw new Error('Tổng xác suất API trả về không xấp xỉ 1.');
      state.prediction=result;state.durationMs=performance.now()-start;
      renderPrediction(result,state.durationMs);
    }catch(err){resetPrediction();setMessage('error','Không thể dự đoán',err.message+' Kiểm tra /health và nhật ký Docker.');}
    finally{state.isPredicting=false;button.disabled=false;button.querySelector('span').textContent='Run TF-C Prediction';}
  }
  function exportCsv(){
    if(!state.prediction)return;
    const result=state.prediction;
    const headings=['source','class_id','softmax_top','response_ms',...Array.from({length:K},(_,i)=>`class_${i}`)];
    const quotedSource='"'+state.sourceName.replaceAll('"','""')+'"';
    const actual=[quotedSource,result.class_id,result.probabilities[result.class_id].toFixed(6),state.durationMs.toFixed(2),...result.probabilities.map(v=>v.toFixed(6))];
    const blob=new Blob(['\uFEFF'+headings.join(',')+'\r\n'+actual.join(',')+'\r\n'],{type:'text/csv;charset=utf-8'});
    const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='tfc_v3_prediction.csv';document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(url);
  }
  function init() {
    state.samples=makeSynthetic('wave');
    $('mode-sample').addEventListener('click',()=>switchMode('sample'));
    $('mode-file').addEventListener('click',()=>switchMode('file'));
    $('sample-select').addEventListener('change',(e)=>{
      state.sampleName=e.target.value;state.samples=makeSynthetic(state.sampleName);state.sourceName=`synthetic:${state.sampleName}`;resetPrediction();updatePreview();
    });
    $('file-input').addEventListener('change',(e)=>handleFile(e.target.files?.[0]));
    const drop=$('drop-zone');
    drop.addEventListener('keydown',(e)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('file-input').click();}});
    ['dragenter','dragover'].forEach(event=>drop.addEventListener(event,(e)=>{e.preventDefault();drop.classList.add('dragover')}));
    ['dragleave','drop'].forEach(event=>drop.addEventListener(event,(e)=>{e.preventDefault();drop.classList.remove('dragover')}));
    drop.addEventListener('drop',(e)=>handleFile(e.dataTransfer?.files?.[0]));
    $('predict-button').addEventListener('click',predict);
    $('export-button').addEventListener('click',exportCsv);
    $('true-label').addEventListener('change',()=>{if(state.prediction)renderPrediction(state.prediction,state.durationMs)});
    let resizeTimeout;window.addEventListener('resize',()=>{clearTimeout(resizeTimeout);resizeTimeout=setTimeout(updatePreview,140)});
    updatePreview();checkBackend();
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
