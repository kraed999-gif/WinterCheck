(() => {
'use strict';
const $ = id => document.getElementById(id);
const idURL = value => encodeURIComponent(value);
const outcomes = {pass:'مجتاز',fail:'غير مجتاز',review:'يحتاج مراجعة'};
const names = {all:'الكشف المشترك',plate:'لوحة المركبة',extinguisher:'طفاية الحريق',triangle:'المثلث العاكس',brake:'أضواء الفرامل',brake_vehicle:'السيارة المستهدفة',tire:'نقشة الإطار'};
const labels = {all:'تم الكشف',all_review:'لم تظهر عناصر بوضوح',plate:'تم تحديد موضع اللوحة',plate_review:'تعذّر تحديد اللوحة',
 extinguisher:'تم رصد الطفاية',extinguisher_review:'الطفاية تحتاج مراجعة',triangle:'تم رصد المثلث',triangle_review:'المثلث يحتاج مراجعة',
 equipment_review:'العنصر يحتاج مراجعة',brake_on:'أضواء الفرامل تبدو مضاءة',brake_off:'أضواء الفرامل تبدو مطفأة',brake_review:'الفرامل تحتاج مراجعة',
 good:'النقشة تبدو بحالة جيدة',bad:'النقشة قد تكون متآكلة',review:'النقشة تحتاج مراجعة'};
const quality = {dark:'الإضاءة ضعيفة. زد الإضاءة ووجّه الكاميرا إلى بند الفحص.',blurred:'الصورة غير واضحة. ثبّت الكاميرا واضبط المسافة.'};
const number = new Intl.NumberFormat('ar-JO',{style:'percent',maximumFractionDigits:1});
const time = new Intl.DateTimeFormat('ar-JO',{dateStyle:'medium',timeStyle:'short',timeZone:'Asia/Amman'});
const formatTime = value => time.format(new Date(value));
const reportURL = id => '/wintercheck-report.html?live=' + idURL(id);
const dashboardURL = '/wintercheck-dashboard.html?live=1';

function element(tag,text,cls) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
async function api(path, options) {
  const response = await fetch('/api/live/' + path,{cache:'no-store',...options});
  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    const error = new Error(body?.error || 'تعذّر الاتصال بخدمة الفحص المحلية.');
    error.status = response.status;
    throw error;
  }
  return body;
}
function announce(target,text,warning=false) {
  target.textContent = text;
  target.dataset.warning = String(warning);
}
function detectionText(hit) {
  return (names[hit.label] || hit.label) + (Number.isFinite(hit.confidence) ? ' · ' + number.format(hit.confidence) : '');
}
function markers(container,result,detailed=true) {
  container.replaceChildren();
  for (const hit of result?.detections || []) {
    const [left, top, right, bottom] = hit.bounds || [];
    if (![left,top,right,bottom].every(Number.isFinite) || right <= left || bottom <= top) continue;
    const box = element('div','', 'wc-box');
    box.dataset.label = hit.label;
    Object.assign(box.style,{left:left*100+'%',top:top*100+'%',width:(right-left)*100+'%',height:(bottom-top)*100+'%'});
    if (detailed) box.append(element('span',detectionText(hit)));
    container.append(box);
  }
}
function appendFindings(target,result) {
  target.replaceChildren();
  if (!result) return;
  for (const hit of result.detections || []) target.append(element('li',detectionText(hit)));
  if (!(result.detections || []).length && Number.isFinite(result.confidence)) {
    target.append(element('li','ثقة التصنيف ' + number.format(result.confidence)));
  }
}

function setupCamera() {
  const inspection = $('inspection-page');
  if (!inspection) return;
  const wrapper = element('div','','wc-mode no-print');
  wrapper.innerHTML = '<button type="button" id="wc-image-mode" aria-pressed="true">رفع صورة</button><button type="button" id="wc-live-mode" aria-pressed="false">كاميرا مباشرة</button>';
  const steps = inspection.querySelector('.quick-steps');
  const workspace = inspection.querySelector('.workspace');
  steps.before(wrapper);
  const panel = element('section','','wc-panel');
  panel.id = 'wc-camera-panel';
  panel.hidden = true;
  panel.innerHTML = `<div class="wc-grid">
    <div class="wc-card">
      <div class="wc-title"><h2>كاميرا اللابتوب</h2><label>بند التحليل <select id="wc-kind"></select></label></div>
      <div class="wc-placeholder" id="wc-placeholder">ابدأ تشغيل الكاميرا لعرض المعاينة.</div>
      <div class="wc-media" id="wc-media" hidden><video id="wc-video" autoplay muted playsinline></video><img id="wc-capture-image" alt="لقطة الدليل المختارة" hidden><div class="wc-overlay" id="wc-overlay" aria-hidden="true"></div></div>
      <div class="wc-actions"><button type="button" class="wc-primary" id="wc-start">تشغيل الكاميرا</button><button type="button" id="wc-stop" disabled>إيقاف الكاميرا</button><button type="button" id="wc-capture" disabled>التقاط صورة</button><button type="button" id="wc-discard" hidden>إلغاء اللقطة</button></div>
    </div>
    <div class="wc-card">
      <h2>نتائج الكشف</h2><p id="wc-status" role="status">الكاميرا متوقفة.</p>
      <ul id="wc-findings" class="wc-findings"></ul><p id="wc-speed" class="wc-note"></p>
      <div id="wc-live-shortcuts"></div><p class="wc-note">للطفاية والمثلث صوّر صندوق المركبة. للوحة والفرامل صوّر الخلف. للإطار قرّب الكاميرا من النقشة.</p>
      <form id="wc-save" hidden>
        <h3>حفظ اللقطة كدليل للتقرير</h3>
        <label>رقم اللوحة كما يظهر عليها<input name="plate" maxlength="24" required dir="auto"></label>
        <label>نوع المركبة<select name="type" required><option value="سيارة ركوب">سيارة ركوب</option><option value="مركبة خدمة">مركبة خدمة</option><option value="مركبة نقل">مركبة نقل</option></select></label>
        <label>مركز الفحص<input name="center" maxlength="80" value="محطة العرض" required></label>
        <button type="submit" class="wc-primary">حفظ وفتح التقرير</button>
        <p id="wc-save-error" role="alert"></p>
      </form>
    </div>
  </div>`;
  workspace.after(panel);
  addLink($('wc-live-shortcuts'),'لوحة الفحوصات المحفوظة',dashboardURL);
  const video = $('wc-video');
  const pic = $('wc-capture-image');
  const picker = $('wc-kind');
  for (const option of $('mode').options) picker.append(option.cloneNode(true));
  picker.value = $('mode').value;
  const status = $('wc-status');
  const overlay = $('wc-overlay');
  const findings = $('wc-findings');
  const form = $('wc-save');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d',{alpha:false});
  let generation = 0;
  let stream, timer, controller, capture, opening = false, saving = false;
  let sourceSerial = 0;
  let imageHeading, imageInstructions;
  function controls() {
    $('wc-start').disabled = Boolean(stream || opening || capture || saving);
    $('wc-stop').disabled = !stream && !opening;
    $('wc-capture').disabled = !stream || video.readyState < 2;
    $('wc-discard').hidden = !capture;
    $('wc-discard').disabled = saving;
    picker.disabled = Boolean(capture || opening);
  }
  function clearResults() {
    markers(overlay,null); appendFindings(findings,null); $('wc-speed').textContent = '';
  }
  function showMedia() {
    $('wc-media').hidden = !stream && !capture;
    $('wc-placeholder').hidden = Boolean(stream || capture);
    video.hidden = !stream;
    pic.hidden = !capture;
  }
  function cancelAnalysis() {
    generation++;
    clearTimeout(timer);
    controller?.abort();
  }
  function stop(text='الكاميرا متوقفة.') {
    ++sourceSerial;
    opening = false;
    cancelAnalysis();
    stream?.getTracks().forEach(track => track.stop());
    stream = undefined;
    video.srcObject = null;
    if (!capture) {clearResults();announce(status,text);}
    showMedia();controls();
  }
  function takeFrame(maxSide) {
    const ratio = Math.min(1,maxSide/Math.max(video.videoWidth,video.videoHeight));
    canvas.width = Math.round(video.videoWidth*ratio);
    canvas.height = Math.round(video.videoHeight*ratio);
    ctx.drawImage(video,0,0,canvas.width,canvas.height);
    return new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.84));
  }
  function showResult(result,elapsed) {
    markers(overlay,result);
    appendFindings(findings,result);
    const needsReview = !result.label || result.label === 'review' || result.label.endsWith('_review');
    if (result.quality !== 'ok') announce(status,quality[result.quality],true);
    else announce(status,labels[result.label] || 'جاهز لمراجعة النتيجة.',needsReview);
    $('wc-speed').textContent = elapsed == null ? '' : 'استجابة آخر تحليل ' + Math.round(elapsed) + ' ms';
  }
  async function tick(token) {
    if (token !== generation || !stream || capture || panel.hidden) return;
    const started=performance.now();
    try {
      const image = await takeFrame(640);
      if (token !== generation || !image) return;
      controller = new AbortController();
      const signal = AbortSignal.any([controller.signal,AbortSignal.timeout(20000)]);
      const result = await api('frame?mode='+idURL(picker.value),{method:'POST',body:image,signal});
      if (token === generation) showResult(result,performance.now()-started);
    } catch (error) {
      if (token === generation) {
        clearResults();
        announce(status,error.status===429?'محرك التحليل مشغول. جارٍ إعادة المحاولة…':(error.message || 'تعذّر تحليل الإطار.'),true);
      }
    } finally {
      if (token === generation) timer = setTimeout(()=>tick(token),Math.max(100,350-(performance.now()-started)));
    }
  }
  $('wc-start').onclick = async () => {
    if (opening || stream || capture) return;
    opening = true; controls();
    const serial = ++sourceSerial;
    announce(status,'بانتظار إذن الكاميرا…');
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera unavailable');
      const next = await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:1280},height:{ideal:720},facingMode:{ideal:'user'}}});
      if (serial !== sourceSerial) {next.getTracks().forEach(track=>track.stop());return;}
      stream = next;
      stream.getVideoTracks().forEach(track=>track.addEventListener('ended',()=>{
        if(stream===next){
          stop();
          announce(status,'انقطع اتصال الكاميرا. أعد التشغيل أو استخدم رفع صورة.',true);
        }
      }));
      video.srcObject = stream;
      showMedia();
      await video.play();
      if (serial !== sourceSerial) return;
      announce(status,'الكاميرا تعمل. جاري التحليل…');
      tick(++generation);
    } catch (error) {
      if (serial !== sourceSerial) return;
      stop();
      const message = error.name==='NotAllowedError' ? 'إذن الكاميرا غير متاح. اسمح بها من المتصفح أو استخدم رفع صورة.' :
        error.name==='NotReadableError' ? 'الكاميرا مشغولة. أغلق التطبيق الآخر أو ارفع صورة.' : 'الكاميرا غير متاحة. استخدم رفع صورة أو تحقّق من إعدادات الجهاز.';
      announce(status,message,true);
    } finally {
      if (serial===sourceSerial) {opening=false;controls();}
    }
  };
  video.addEventListener('loadeddata',controls);
  $('wc-stop').onclick=()=>stop();
  picker.onchange=()=>{
    cancelAnalysis();clearResults();
    if (stream && video.readyState>=2) {announce(status,'جاري تحليل البند المحدّد…');tick(generation);}
  };
  $('wc-capture').onclick = async () => {
    if (!stream || video.readyState<2 || capture) return;
    $('wc-capture').disabled=true;
    const token=++generation;
    clearTimeout(timer);controller?.abort();
    try {
      const image=await takeFrame(960);
      if (token!==generation) return;
      if (!image) throw new Error('تعذّر التقاط الصورة. حاول مرة ثانية.');
      capture={image,mode:picker.value,id:crypto.randomUUID().replaceAll('-','')};
      pic.src=URL.createObjectURL(image);
      stop();
      clearResults();showMedia();controls();
      form.hidden=false;$('wc-save-error').textContent='';
      announce(status,'تم التقاط الصورة. أدخل البيانات لحفظها وتحليل نفس اللقطة في التقرير.');
      form.elements.namedItem('plate').focus();
    } catch (error) {
      announce(status,error.message,true);controls();
      if (stream) tick(generation);
    }
  };
  $('wc-discard').onclick=()=>{
    if (!capture || saving) return;
    URL.revokeObjectURL(pic.src);pic.removeAttribute('src');
    capture=undefined;form.hidden=true;form.reset();stop();
    $('wc-start').focus();
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    if (!capture || saving) return;
    saving=true;controls();
    const submit = form.querySelector('[type=submit]');
    submit.disabled=true;$('wc-save-error').textContent='';
    try {
      const data=new FormData(form);
      data.set('capture_id',capture.id);data.set('image',capture.image,'evidence.jpg');
      const saved=await api('reports?mode='+idURL(capture.mode),{method:'POST',body:data,signal:AbortSignal.timeout(60000)});
      location.assign(reportURL(saved.id));
    } catch (error) {
      $('wc-save-error').textContent=error.message || 'تعذّر حفظ اللقطة. يمكنك إعادة المحاولة.';
    } finally {saving=false;submit.disabled=false;controls();}
  };
  function switchMode(live) {
    if (saving) return;
    if (live === !panel.hidden) return;
    if (live) {
      if (!capture) picker.value=$('mode').value;
      if (typeof closeCamera === 'function') closeCamera();
      imageHeading = $('heading').textContent;
      imageInstructions = $('instructions').textContent;
      $('heading').textContent = 'الفحص المباشر بالكاميرا';
      $('instructions').textContent = 'وجّه الكاميرا نحو البند المختار. التقط الصورة المناسبة لإرفاقها بالتقرير.';
    } else {
      stop();
      $('heading').textContent = imageHeading;
      $('instructions').textContent = imageInstructions;
    }
    panel.hidden=!live;steps.hidden=workspace.hidden=live;
    $('wc-image-mode').setAttribute('aria-pressed',String(!live));
    $('wc-live-mode').setAttribute('aria-pressed',String(live));
  }
  $('wc-live-mode').onclick=()=>switchMode(true);
  $('wc-image-mode').onclick=()=>switchMode(false);
  new MutationObserver(()=>{if (inspection.hidden) stop();}).observe(inspection,{attributes:true,attributeFilter:['hidden']});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('pagehide',()=>stop());
  if (new URLSearchParams(location.search).get('live')==='1') switchMode(true);
}


function addLink(parent,text,url) {
  const link=element('a',text,'wc-link');
  link.href=url;parent.append(link);return link;
}
function appendFact(list,title,value) {
  const row=element('div');row.append(element('dt',title),element('dd',value));list.append(row);
}
async function setupReport(identifier) {
  document.body.classList.add('wc-db-report');
  const demo = document.querySelector('main');
  demo.hidden=true;
  const report=element('main','','wc-shell');
  demo.after(report);
  report.innerHTML=`<div class="wc-title"><div><p class="wc-note">WinterCheck · التقرير الذكي</p><h1>تقرير الفحص بالكاميرا</h1></div><div class="wc-actions no-print" id="wc-report-actions"></div></div>
    <p id="wc-report-status" role="status">جاري تحميل التقرير…</p>
    <div id="wc-report-content" hidden>
      <dl id="wc-report-facts" class="wc-facts wc-card"></dl>
      <div class="wc-grid">
        <section class="wc-card"><h2>الدليل البصري</h2>
          <div class="wc-media"><img id="wc-proof" alt="صورة الدليل المعتمدة لهذا الفحص"><div class="wc-overlay" id="wc-proof-marks" aria-hidden="true"></div></div>
        </section>
        <section class="wc-card"><h2>نتائج المودل</h2><p id="wc-proof-label"></p><ul id="wc-proof-list"></ul>
          <p class="wc-note">راجع البنود التي لم تظهر في الصورة يدويًا. صلاحية المركبة تحتاج فحصًا مباشرًا.</p>
          <form id="wc-approve-form" class="no-print" hidden><h3>مراجعة نتيجة الفحص</h3>
            <label>اسم المراجع<input name="reviewer" required maxlength="80"></label>
            <label>القرار على البند المصوّر<select name="status" required><option value="">اختار الحالة</option><option value="pass">مجتاز</option><option value="fail">غير مجتاز</option><option value="review">يحتاج مراجعة إضافية</option></select></label>
            <label>سبب القرار<textarea name="notes" required maxlength="600"></textarea></label>
            <button type="submit" class="wc-primary">اعتماد المراجعة</button>
          </form>
        </section>
      </div>
      <section class="wc-card"><h2>سجل الإجراءات</h2><ul id="wc-report-audit"></ul></section>
    </div>`;
  const actions=$('wc-report-actions');
  addLink(actions,'لوحة الفحوصات المحفوظة',dashboardURL);
  addLink(actions,'فحص جديد','/?live=1&mode=all');
  const print=element('button','طباعة / حفظ PDF');
  print.type='button';print.disabled=true;print.onclick=()=>window.print();actions.append(print);
  const form=$('wc-approve-form');
  const status=$('wc-report-status');
  async function render() {
    const data=await api('reports/'+idURL(identifier));
    const facts=$('wc-report-facts');
    facts.replaceChildren();
    for(const pair of [['رقم التقرير',data.id],['رقم اللوحة',data.plate],['نوع المركبة',data.vehicle_type],
      ['مركز الفحص',data.center],['بند الفحص',names[data.mode]],['وقت الالتقاط',formatTime(data.captured_at)],
      ['حالة المراجعة',data.approved_at?'معتمد · '+outcomes[data.status]:'بانتظار المراجعة'],
      ['المراجع',data.reviewer],['سبب القرار',data.notes]]) {
      if(pair[1])appendFact(facts,...pair);
    }
    $('wc-proof').src='/api/live/reports/'+idURL(identifier)+'/image';
    markers($('wc-proof-marks'),data.automatic,false);
    $('wc-proof-label').textContent=quality[data.quality] || labels[data.automatic.label] || 'الحالة تحتاج مراجعة.';
    appendFindings($('wc-proof-list'),data.automatic);
    $('wc-report-audit').replaceChildren(...data.audit.map(event=>element('li',
      (event.action==='approved'?'اعتماد المراجعة · '+event.reviewer:'حفظ اللقطة المختارة')+' · '+formatTime(event.time))));
    form.hidden=Boolean(data.approved_at);$('wc-report-content').hidden=false;
    print.disabled=false;announce(status,data.approved_at?'تم اعتماد المراجعة وحفظها.':'راجع الدليل ونتيجة التحليل قبل الاعتماد.');
  }
  form.onsubmit=async event=>{
    event.preventDefault();
    const submit=form.querySelector('button');
    submit.disabled=true;
    try {
      await api('reports/'+idURL(identifier)+'/approve',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(Object.fromEntries(new FormData(form)))});
      await render();
    } catch(error) {announce(status,error.message,true);}
    finally{submit.disabled=false;}
  };
  try {await render();}
  catch(error){announce(status,error.message,true);}
}

async function setupDashboard() {
  const demo=$('layout');
  if(!demo)return;
  const jump=element('div','','wc-dashboard-jump');
  addLink(jump,'الفحوصات المحفوظة من الكاميرا',dashboardURL);
  const top=demo.querySelector('.top-actions');
  top?.prepend(jump);
  if(new URLSearchParams(location.search).get('live')!=='1')return;
  if(demo.hidden)return;
  demo.hidden=true;
  const live=element('main','','wc-shell');
  demo.after(live);
  live.innerHTML=`<div class="wc-title"><div><p class="wc-note">WinterCheck · لوحة المتابعة</p><h1>سجل الفحوصات المحفوظة</h1></div><div class="wc-actions" id="wc-db-actions"></div></div>
    <div class="wc-facts wc-card" id="wc-totals"></div>
    <section class="wc-card"><div class="wc-title"><h2>تقارير الكاميرا</h2><label>بحث باللوحة أو التقرير <input id="wc-filter" type="search" dir="auto"></label></div>
    <p id="wc-db-status" role="status">جاري تحميل التقارير…</p>
    <div class="wc-table"><table><thead><tr><th>رقم التقرير</th><th>رقم اللوحة</th><th>مركز الفحص</th><th>وقت الالتقاط</th><th>حالة المراجعة</th><th>التفاصيل</th></tr></thead><tbody id="wc-db-rows"></tbody></table></div></section>`;
  const actions=$('wc-db-actions');
  addLink(actions,'فحص جديد','/?live=1&mode=all');
  addLink(actions,'لوحة العرض التجريبية','/wintercheck-dashboard.html');
  let reports=[];
  const normal=text=>text.replace(/[٠-٩۰-۹]/g,d=>String(d.charCodeAt(0)-(d<='٩'?0x660:0x6f0))).replace(/[-\s]/g,'').toLowerCase();
  function render() {
    const approved=reports.filter(row=>row.approved_at);
    $('wc-totals').replaceChildren();
    for(const pair of [['إجمالي الفحوصات',reports.length],['بانتظار الاعتماد',reports.length-approved.length],
      ['مجتاز بعد المراجعة',approved.filter(row=>row.status==='pass').length],
      ['غير مجتاز بعد المراجعة',approved.filter(row=>row.status==='fail').length],
      ['مراجعة إضافية',approved.filter(row=>row.status==='review').length]])appendFact($('wc-totals'),pair[0],String(pair[1]));
    const term=normal($('wc-filter').value);
    const matches=reports.filter(row=>[row.id,row.plate].some(value=>normal(value).includes(term)));
    const rows=$('wc-db-rows');
    rows.replaceChildren();
    for(const item of matches){
      const row=rows.insertRow();
      for(const value of [item.id,item.plate,item.center,formatTime(item.captured_at),item.approved_at?outcomes[item.status]:'بانتظار المراجعة']){
        const cell=row.insertCell();cell.dir='auto';cell.textContent=value;
      }
      addLink(row.insertCell(),'عرض التقرير',reportURL(item.id));
    }
    announce($('wc-db-status'),matches.length?'':'ما في تقارير تطابق البحث.');
  }
  const refresh=async()=>{
    try {reports=await api('reports');render();}
    catch(error){announce($('wc-db-status'),error.message,true);}
  };
  $('wc-filter').oninput=render;
  window.addEventListener('pageshow',refresh);
  await refresh();
}
const params=new URLSearchParams(location.search);
if(location.pathname==='/wintercheck-report.html' && params.has('live')) setupReport(params.get('live'));
else if(location.pathname==='/wintercheck-dashboard.html') setupDashboard();
else if(location.pathname==='/') setupCamera();
})();

