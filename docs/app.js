const MODELS = [
  {id:'cnn', name:'CNN', description:'Convolutional Neural Network'},
  {id:'vit', name:'Vision Transformer', description:'Patch-based self-attention'},
  {id:'resnet18', name:'ResNet18', description:'Residual convolutional backbone'}
];
const data = {};
let selected = 'cnn', tab = 'performance';
const $ = id => document.getElementById(id);
const pct = value => typeof value === 'number' ? (value * 100).toFixed(2) + '%' : 'Chưa có dữ liệu';
const number = value => typeof value === 'number' ? value.toLocaleString('vi-VN') : '—';
const node = (tag, className, text) => { const el=document.createElement(tag); if(className)el.className=className; if(text!==undefined)el.textContent=text; return el; };
const empty = text => node('p','empty',text);

function cards(){
  const parent=$('model-cards'); parent.replaceChildren();
  MODELS.forEach((m,i)=>{
    const card=node('button','card'+(m.id===selected?' selected':'')); card.type='button';
    card.append(node('div','number',`MODEL 0${i+1}`),node('h3','',m.name),node('p','desc',m.description));
    const score=node('p','accuracy',pct(data[m.id]?.performance?.accuracy));
    if(data[m.id]?.performance?.accuracy!==undefined)score.append(node('small','','TEST ACCURACY'));
    card.append(score); card.onclick=()=>{selected=m.id; cards(); render(); $('detail').scrollIntoView({behavior:'smooth',block:'start'});}; parent.append(card);
  });
}
function metrics(report){
  const box=node('div','metric-grid'); const p=report.performance;
  if(!p)return empty('Chưa có báo cáo. Chạy train để tạo file JSON cho mô hình này.');
  [['Tổng tham số',number(p.total_parameters)],['Tham số được train',number(p.trainable_parameters)],['Accuracy',pct(p.accuracy)],['Precision · macro',pct(p.precision)],['Recall · macro',pct(p.recall)],['F1-score · macro',pct(p.f1_score)]].forEach(([label,value])=>{const e=node('div','metric');e.append(node('span','',label),node('strong','',value));box.append(e);});
  return box;
}
function configuration(report){
  const c=report.configuration;if(!c)return empty('Chưa có cấu hình. Chạy train để xuất báo cáo.');
  const box=node('div','config-grid');
  [['Image preprocessing',c.preprocessing],['Data configuration',c.data],['Hyperparameters',c.hyperparameters]].forEach(([title,values])=>{
    const e=node('div','config');e.append(node('h4','',title));const dl=node('dl');
    Object.entries(values||{}).forEach(([key,value])=>{dl.append(node('dt','',key.replaceAll('_',' ')),node('dd','',String(value)));});e.append(dl);box.append(e);
  });return box;
}
function lossChart(report){
  const history=report.history;if(!history?.length)return empty('Chưa có loss curves. Chạy train để ghi loss theo từng epoch.');
  const box=node('div');const legend=node('div','legend');legend.append(node('span','train','● Train loss'),node('span','val','● Validation loss'));box.append(legend);
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 800 330');svg.setAttribute('class','chart');svg.setAttribute('role','img');svg.setAttribute('aria-label','Train loss và validation loss qua từng epoch');
  const max=Math.max(...history.flatMap(h=>[h.train_loss,h.validation_loss]))*1.1 || 1;
  const add=(tag,attrs,text)=>{const e=document.createElementNS(svg.namespaceURI,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(text)e.textContent=text;svg.append(e);};
  for(let i=0;i<=4;i++){let y=35+i*62;add('line',{x1:55,y1:y,x2:770,y2:y,class:'grid'});add('text',{x:8,y:y+4},(max*(1-i/4)).toFixed(2));}
  const x=i=>55+(history.length===1?0:i*715/(history.length-1)); const y=v=>283-v/max*248;
  [['train_loss','train'],['validation_loss','val']].forEach(([key,cls])=>add('polyline',{points:history.map((h,i)=>`${x(i)},${y(h[key])}`).join(' '),class:cls}));
  history.forEach((h,i)=>add('text',{x:x(i)-3,y:310},String(h.epoch)));box.append(svg);return box;
}
function matrix(report){const parent=$('matrix');parent.replaceChildren();const rows=report.confusion_matrix;if(!rows?.length){parent.append(empty('Chưa có confusion matrix.'));return;}
  const table=node('table');const head=node('tr');head.append(node('th','','Thật ↓ / Đoán →'));for(let i=0;i<10;i++)head.append(node('th','',String(i)));table.append(head);
  const max=Math.max(...rows.flat());rows.forEach((row,i)=>{const tr=node('tr');tr.append(node('th','',String(i)));row.forEach((v,j)=>{const td=node('td','',String(v));td.style.background=`rgba(${i===j?'90,211,186':'242,143,112'},${0.08+v/max*0.8})`;tr.append(td);});table.append(tr);});parent.append(table);
}
function f1(report){const parent=$('f1-classes');parent.replaceChildren();if(!report.f1_by_class?.length){parent.append(empty('Chưa có F1-score theo nhãn.'));return;}
  report.f1_by_class.forEach((value,i)=>{const row=node('div','f1-row');const track=node('div','track');const fill=node('div','fill');fill.style.width=`${value*100}%`;track.append(fill);row.append(node('strong','',String(i)),track,node('span','',pct(value)));parent.append(row);});
}
function render(){const model=MODELS.find(m=>m.id===selected);const report=data[selected]||{};$('detail-title').textContent=model.name;
  document.querySelectorAll('.tab').forEach(b=>{const active=b.dataset.tab===tab;b.classList.toggle('active',active);b.setAttribute('aria-selected',String(active));});
  $('tab-content').replaceChildren(tab==='performance'?metrics(report):tab==='configuration'?configuration(report):lossChart(report));matrix(report);f1(report);
}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;render();});
Promise.all(MODELS.map(async m=>{try{const response=await fetch(`data/${m.id}.json`,{cache:'no-store'});if(response.ok)data[m.id]=await response.json();}catch(error){console.warn(`Cannot load ${m.id} report`,error);}})).then(()=>{cards();render();});
